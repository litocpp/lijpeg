module lijpeg;
import :encoder;
import :encode_tables;
import :state;
import licompto;
import liffto;

using namespace rstd::prelude;

namespace lijpeg
{
namespace
{
struct Output {
    mut_ref<dyn<rstd::io::Write>> sink;
    usize                         limit;
    array<u8, 8192>               buffer;
    usize                         used {}, written {};
    Option<Error>                 failure;

    void flush() {
        if (failure || used == usize()) return;
        auto sent = rstd::io::write_all(*sink, buffer.as_slice().subslice(usize(), used));
        if (! sent) {
            failure = Some(Error::Io(sent.unwrap_err()).at(written));
            return;
        }
        written += used;
        used = usize();
    }

    void put(unsigned value) {
        if (failure) return;
        if (used == limit - written) {
            failure = Some(Error::LimitExceeded().at(limit));
            return;
        }
        buffer[used++] = u8(value);
        if (used == buffer.len()) flush();
    }

    void word(unsigned value) {
        put(value >> 8);
        put(value & 255);
    }

    void marker(unsigned id, unsigned length) {
        put(0xff);
        put(id);
        word(length);
    }
};

struct Code {
    unsigned bits {}, length {};
};

using Codes   = array<Code, 256>;
using Samples = array<f64, 64>;

struct ComponentTables {
    array<double, 64> scale;
    Codes             dc, ac;

    void
    quantizers(Output& output, unsigned id, const array<unsigned, 64>& base, unsigned quality) {
        const auto factor = quality < 50 ? 5000 / quality : 200 - quality * 2;
        output.marker(0xdb, 67);
        output.put(id);
        for (auto index : zigzag) {
            const auto step =
                rstd::cmp::min(255u, rstd::cmp::max(1u, (base[usize(index)] * factor + 50) / 100));
            output.put(step);
            scale[usize(index)] = 1.0 / step;
        }
    }

    static void huffman(Output&         output,
                        unsigned        id,
                        slice<unsigned> counts,
                        slice<unsigned> symbols,
                        Codes&          codes) {
        auto book = licompto::CanonicalHuffman<256>::from_counts(counts, symbols).unwrap();
        book.visit_codes(16, [&](unsigned symbol, unsigned length, unsigned bits) {
            codes[usize(symbol)] = { bits, length };
        });
        output.marker(0xc4, 19 + static_cast<unsigned>(symbols.len().to_primitive()));
        output.put(id);
        for (auto count : counts) output.put(count);
        for (auto symbol : symbols) output.put(symbol);
    }
};

struct Encoder {
    Output          output;
    ComponentTables luma, chroma;
    unsigned        bits {}, pending {};
    int             y_dc {}, cb_dc {}, cr_dc {};

    void header(unsigned width, unsigned height, unsigned quality) {
        output.word(0xffd8);
        output.marker(0xe0, 16);
        for (unsigned value : { 'J', 'F', 'I', 'F' }) output.put(value);
        for (unsigned value : { 0, 1, 1, 0, 0, 1, 0, 1, 0, 0 }) output.put(value);

        luma.quantizers(output, 0, luma_quantization, quality);
        chroma.quantizers(output, 1, chroma_quantization, quality);
        output.marker(0xc0, 17);
        output.put(8);
        output.word(height);
        output.word(width);
        // Three components, with four Y blocks and one block each of Cb and Cr per MCU.
        for (unsigned value : { 3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1 }) output.put(value);

        ComponentTables::huffman(
            output, 0x00, luma_dc_counts.as_slice(), dc_symbols.as_slice(), luma.dc);
        ComponentTables::huffman(
            output, 0x10, luma_ac_counts.as_slice(), luma_ac_symbols.as_slice(), luma.ac);
        ComponentTables::huffman(
            output, 0x01, chroma_dc_counts.as_slice(), dc_symbols.as_slice(), chroma.dc);
        ComponentTables::huffman(
            output, 0x11, chroma_ac_counts.as_slice(), chroma_ac_symbols.as_slice(), chroma.ac);
        output.marker(0xda, 12);
        for (unsigned value : { 3, 1, 0, 2, 0x11, 3, 0x11, 0, 63, 0 }) output.put(value);
    }

    void emit(unsigned value, unsigned length) {
        bits = (bits << length) | value;
        pending += length;
        while (pending >= 8) {
            pending -= 8;
            const auto byte = (bits >> pending) & 255u;
            output.put(byte);
            if (byte == 255) output.put(0);
        }
    }

    void emit(Code code) { emit(code.bits, code.length); }

    void coefficient(const Codes& codes, unsigned run, int value) {
        const auto magnitude = static_cast<unsigned>(value < 0 ? -value : value);
        const auto length    = 32u - u32(magnitude).leading_zeros().to_primitive();
        emit(codes[usize((run << 4) | length)]);
        if (length) emit(value < 0 ? (1u << length) - 1 - magnitude : magnitude, length);
    }

    void block(Samples& values, const ComponentTables& tables, int& last_dc) {
        liffto::forward_dct_8x8(values, values);
        auto quantize = [&](usize index) {
            const auto scaled = values[index].to_primitive() * tables.scale[index];
            return static_cast<int>(scaled < 0 ? scaled - 0.5 : scaled + 0.5);
        };
        const auto dc = quantize(usize());
        coefficient(tables.dc, 0, dc - last_dc);
        last_dc      = dc;
        unsigned run = 0;
        for (usize i(1); i < usize(64); ++i) {
            const auto ac = quantize(usize(zigzag[i]));
            if (! ac) {
                ++run;
                continue;
            }
            while (run >= 16) {
                emit(tables.ac[usize(0xf0)]);
                run -= 16;
            }
            coefficient(tables.ac, run, ac);
            run = 0;
        }
        if (run) emit(tables.ac[usize()]);
    }

    auto mcu(licolor::PixelView pixels, unsigned x, unsigned y, AlphaMode alpha) -> bool {
        const unsigned    channels = pixels.format == licolor::PixelFormat::Rgba8 ? 4 : 3;
        array<Samples, 4> luma_blocks;
        Samples           cb {}, cr {};
        for (unsigned dy = 0; dy < 16; ++dy) {
            const auto row =
                usize(rstd::cmp::min(y + dy, pixels.height.to_primitive() - 1)) * pixels.stride;
            for (unsigned dx = 0; dx < 16; ++dx) {
                const auto offset =
                    row + usize(rstd::cmp::min(x + dx, pixels.width.to_primitive() - 1) * channels);
                if (channels == 4 && alpha == AlphaMode::RequireOpaque &&
                    pixels.bytes[offset + usize(3)] != u8(255))
                    return false;
                const double r                  = pixels.bytes[offset].to_primitive();
                const double g                  = pixels.bytes[offset + usize(1)].to_primitive();
                const double b                  = pixels.bytes[offset + usize(2)].to_primitive();
                const auto   luma_index         = usize((dy / 8) * 2 + dx / 8);
                const auto   sample             = usize((dy % 8) * 8 + dx % 8);
                luma_blocks[luma_index][sample] = f64(0.299 * r + 0.587 * g + 0.114 * b - 128);
                // Average the centered chroma over each 2x2 cell, extending the last row and column.
                const auto chroma_index = usize((dy / 2) * 8 + dx / 2);
                cb[chroma_index] += f64((-0.168736 * r - 0.331264 * g + 0.5 * b) * 0.25);
                cr[chroma_index] += f64((0.5 * r - 0.418688 * g - 0.081312 * b) * 0.25);
            }
        }
        for (auto& samples : luma_blocks) block(samples, luma, y_dc);
        block(cb, chroma, cb_dc);
        block(cr, chroma, cr_dc);
        return true;
    }

    auto finish() -> JpegResult<empty> {
        if (pending) emit((1u << (8 - pending)) - 1, 8 - pending);
        output.word(0xffd9);
        output.flush();
        if (output.failure) return Err(output.failure.take().unwrap());
        auto flushed = output.sink->flush();
        if (! flushed) return Err(Error::Io(flushed.unwrap_err()).at(output.written));
        return Ok(empty {});
    }
};
} // namespace

auto encode(licolor::PixelView pixels, mut_ref<dyn<rstd::io::Write>> sink, EncodeOptions options)
    -> JpegResult<empty> {
    if (pixels.format != licolor::PixelFormat::Rgb8 && pixels.format != licolor::PixelFormat::Rgba8)
        return Err(Error::Unsupported());
    const auto width = pixels.width.to_primitive(), height = pixels.height.to_primitive();
    if (! width || ! height || width > 65535 || height > 65535 || ! options.quality ||
        options.quality > 100 || ! pixels.validate())
        return Err(Error::InvalidData());
    Encoder encoder { .output = { sink, options.max_output_bytes } };
    encoder.header(width, height, options.quality);
    for (unsigned y = 0; y < height; y += 16) {
        for (unsigned x = 0; x < width; x += 16) {
            if (encoder.output.failure) return Err(encoder.output.failure.take().unwrap());
            if (! encoder.mcu(pixels, x, y, options.alpha)) return Err(Error::Unsupported());
        }
    }
    return encoder.finish();
}
} // namespace lijpeg
