module;
#include <rstd/macro.hpp>
module lijpeg;
import :decode_common;
import :decoder;
import :entropy;
import :entropy_tables;
import :input;
import :render;
import :state;

using namespace rstd::prelude;
using namespace rstd::literals;
using rstd::size_t;

namespace lijpeg
{
namespace
{
enum Marker : unsigned
{
    Tem            = 0x01,
    SofBaseline    = 0xc0,
    SofExtended    = 0xc1,
    SofProgressive = 0xc2,
    Dht            = 0xc4,
    Dac            = 0xcc,
    Rst0           = 0xd0,
    Rst7           = 0xd7,
    Soi            = 0xd8,
    Eoi            = 0xd9,
    Sos            = 0xda,
    Dqt            = 0xdb,
    Dnl            = 0xdc,
    Dri            = 0xdd,
    Dhp            = 0xde,
    Exp            = 0xdf,
    App0           = 0xe0,
    App1           = 0xe1,
    App2           = 0xe2,
    App13          = 0xed,
    App14          = 0xee,
    App15          = 0xef,
    Com            = 0xfe
};

struct Segment {
    unsigned  marker;
    slice<u8> payload;
    usize     offset;
    bool      has_icc_profile = false;
};

auto value(slice<u8> bytes, usize index) noexcept -> unsigned {
    return bytes[index].to_primitive();
}

auto be16(slice<u8> bytes, usize index) noexcept -> unsigned {
    return (value(bytes, index) << 8) | value(bytes, index + usize(1));
}

auto subspan(slice<u8> bytes, usize start, usize count) noexcept -> slice<u8> {
    return bytes.subslice(start, count);
}

auto standalone(unsigned marker) noexcept -> bool {
    return marker == Tem || (marker >= Rst0 && marker <= Eoi);
}

auto segment_error(Error error, usize start) -> Error {
    if (error.is_UnexpectedEof()) return rstd::move(error).at(start);
    return error;
}

using limediameta::PacketKind;

auto read_packet(Input&                       input,
                 usize                        size,
                 const limediameta::Metadata& metadata,
                 PacketKind                   kind,
                 usize                        trailing = {}) -> JpegResult<empty> {
    if (! metadata.wants(kind)) return input.discard(size + trailing);
    auto storage = metadata.allocate(size);
    if (storage.is_err())
        return Err(storage.unwrap_err() == limediameta::Error::LimitExceeded
                       ? Error::LimitExceeded()
                       : Error::Allocation());
    auto bytes = storage.unwrap();
    rstd_try(input.read_exact(bytes.deref_mut()));
    if (trailing != usize()) rstd_try(input.discard(trailing));
    auto stored = metadata.store(kind, rstd::move(bytes));
    if (stored.is_err()) return Err(Error::LimitExceeded());
    return Ok(empty {});
}

auto read_app1(Input& input, usize size, const limediameta::Metadata& metadata)
    -> JpegResult<empty> {
    constexpr auto exif = "Exif\0\0"_bytes;
    constexpr auto xmp  = "http://ns.adobe.com/xap/1.0/\0"_bytes;
    if (size < exif.len()) return input.discard(size);
    auto prefix = rstd_try(input.take(exif.len()));
    size -= exif.len();
    if (prefix == exif) return read_packet(input, size, metadata, PacketKind::Exif);
    const auto tail = xmp.subslice(exif.len(), xmp.len() - exif.len());
    if (size < tail.len() || prefix != xmp.subslice(usize(), exif.len()))
        return input.discard(size);
    auto suffix = rstd_try(input.take(tail.len()));
    size -= tail.len();
    if (suffix != tail) return input.discard(size);
    return read_packet(input, size, metadata, PacketKind::Xmp);
}

auto read_app13(Input& input, usize size, const limediameta::Metadata& metadata)
    -> JpegResult<empty> {
    constexpr auto signature = "Photoshop 3.0\0"_bytes;
    if (size < signature.len()) return input.discard(size);
    auto prefix = rstd_try(input.take(signature.len()));
    size -= signature.len();
    if (prefix != signature) return input.discard(size);
    while (size >= usize(12)) {
        auto header = rstd_try(input.take(usize(7)));
        size -= usize(7);
        if (header.subslice(usize(), usize(4)) != "8BIM"_bytes) break;
        const auto id = be16(header, usize(4));
        // Both the Pascal name and the resource data are padded to even lengths.
        const auto name = usize(value(header, usize(6)) | 1u);
        if (name + usize(4) > size) break;
        rstd_try(input.discard(name));
        auto length = rstd_try(input.take(usize(4)));
        size -= name + usize(4);
        const auto count =
            usize(u32::from_be_bytes(
                      { length[usize()], length[usize(1)], length[usize(2)], length[usize(3)] })
                      .to_primitive());
        if (count > size || count % usize(2) > size - count) break;
        if (id == 0x0404)
            return read_packet(input, count, metadata, PacketKind::Iptc, size - count);
        const auto padded = count + count % usize(2);
        rstd_try(input.discard(padded));
        size -= padded;
    }
    return input.discard(size);
}

auto next_segment(Input& input, State& state, Option<usize> input_limit_without_masks)
    -> JpegResult<Segment> {
    auto& frame = state.frame;
    auto  start = input.position();
    auto  code  = next_marker(input);
    if (code.is_err()) return Err(code.unwrap_err());
    auto marker = code.unwrap();
    if (standalone(marker)) return Ok(Segment { marker, {}, start });
    auto bytes = input.take(usize(2));
    if (bytes.is_err()) return Err(segment_error(bytes.unwrap_err(), start));
    auto length = usize(be16(bytes.unwrap(), usize()));
    if (length < usize(2)) return Err(Error::InvalidData().at(start));
    auto        count    = length - usize(2);
    const auto& metadata = state.limits.metadata;
    if ((marker == App1 && (metadata.wants(PacketKind::Exif) || metadata.wants(PacketKind::Xmp))) ||
        (marker == App13 && metadata.wants(PacketKind::Iptc))) {
        auto read =
            marker == App1 ? read_app1(input, count, metadata) : read_app13(input, count, metadata);
        if (read.is_err()) {
            auto error = read.unwrap_err();
            if (error.is_Io()) return Err(rstd::move(error));
            return Err(rstd::move(error).at(start));
        }
        return Ok(Segment { marker, {}, start });
    }
    if (marker == Com || (marker > App0 && marker <= App15 && marker != App14)) {
        bool       has_icc_profile = false;
        const auto icc_signature   = "ICC_PROFILE"_bytes;
        if (marker == App2 && count >= icc_signature.len()) {
            auto prefix = input.take(icc_signature.len());
            if (prefix.is_err()) return Err(segment_error(prefix.unwrap_err(), start));
            has_icc_profile = prefix.unwrap() == icc_signature;
            count -= icc_signature.len();
        }
        auto discarded = input.discard(count);
        if (discarded.is_err()) return Err(segment_error(discarded.unwrap_err(), start));
        return Ok(Segment { marker, {}, start, has_icc_profile });
    }
    auto payload = input.take(count);
    if (payload.is_err() && ! frame.ac_masks.is_empty() && ! frame.has_dc_storage()) {
        auto error = payload.unwrap_err();
        if (! error.is_Allocation()) return Err(segment_error(rstd::move(error), start));
        frame.ac_masks = {};
        if (input_limit_without_masks.is_some()) {
            auto restored = input.set_buffer_limit(*input_limit_without_masks);
            if (restored.is_err()) return Err(restored.unwrap_err());
        }
        payload = input.take(count);
    }
    if (payload.is_err()) return Err(segment_error(payload.unwrap_err(), start));
    return Ok(Segment { marker, payload.unwrap(), start });
}

auto starts_with(slice<u8> bytes, slice<u8> prefix) noexcept -> bool {
    return bytes.len() >= prefix.len() && subspan(bytes, usize(), prefix.len()) == prefix;
}

constexpr auto ceil_div(size_t n, size_t d) noexcept -> size_t {
    return (n + d - 1) / d;
}

auto parse_frame(Frame& frame, Segment segment, Mode mode) -> JpegResult<empty> {
    auto bytes = segment.payload;
    if (frame.count != 0 || bytes.len() < usize(6))
        return Err(Error::InvalidData().at(segment.offset));
    auto count = value(bytes, usize(5));
    if (bytes.len() != usize(6 + 3 * count) || count == 0)
        return Err(Error::InvalidData().at(segment.offset));
    auto width  = be16(bytes, usize(3));
    auto height = be16(bytes, usize(1));
    if (width == 0) return Err(Error::InvalidData().at(segment.offset));
    if (height == 0 || value(bytes, usize(0)) != 8 || (count != 1 && count != 3 && count != 4))
        return Err(Error::Unsupported().at(segment.offset));

    frame.count         = count;
    frame.header.width  = u32(width);
    frame.header.height = u32(height);
    frame.header.mode   = mode;
    for (unsigned index = 0; index < count; ++index) {
        auto  start           = usize(6 + 3 * index);
        auto& component       = frame.components[usize(index)];
        auto  sampling        = value(bytes, start + usize(1));
        component.id          = value(bytes, start);
        component.h           = sampling >> 4;
        component.v           = sampling & 15;
        component.quant_table = value(bytes, start + usize(2));
        if (component.h == 0 || component.h > 4 || component.v == 0 || component.v > 4 ||
            component.quant_table >= 4)
            return Err(Error::InvalidData().at(segment.offset));
        for (unsigned earlier = 0; earlier < index; ++earlier)
            if (frame.components[usize(earlier)].id == component.id)
                return Err(Error::InvalidData().at(segment.offset));
        if (component.h > frame.max_h) frame.max_h = component.h;
        if (component.v > frame.max_v) frame.max_v = component.v;
    }

    frame.mcu_cols = usize(ceil_div(width, 8 * frame.max_h));
    frame.mcu_rows = usize(ceil_div(height, 8 * frame.max_v));
    for (unsigned index = 0; index < count; ++index) {
        auto& component         = frame.components[usize(index)];
        component.sample_width  = usize(ceil_div(width * component.h, frame.max_h));
        component.sample_height = usize(ceil_div(height * component.v, frame.max_v));
        component.blocks_wide   = usize(ceil_div(component.sample_width.to_primitive(), 8));
        component.blocks_high   = usize(ceil_div(component.sample_height.to_primitive(), 8));
        component.block_stride  = frame.mcu_cols * usize(component.h);
        component.padded_rows   = frame.mcu_rows * usize(component.v);
    }
    return Ok(empty {});
}

auto parse_quantization(State& state, Segment segment) -> JpegResult<empty> {
    auto data = segment.payload;
    if (data.is_empty()) return Err(Error::InvalidData().at(segment.offset));
    for (usize offset {}; offset < data.len();) {
        auto info      = value(data, offset++);
        auto precision = info >> 4;
        auto index     = info & 15;
        if (precision > 1 || index >= 4) return Err(Error::InvalidData().at(segment.offset));
        auto width = usize(precision + 1);
        if (data.len() - offset < usize(64) * width)
            return Err(Error::InvalidData().at(segment.offset));
        for (unsigned i = 0; i < 64; ++i) {
            auto sample = precision == 0 ? value(data, offset) : be16(data, offset);
            if (sample == 0) return Err(Error::InvalidData().at(segment.offset));
            state.quantization_tables[usize(index)][usize(zigzag[usize(i)])] = u16(sample);
            offset += width;
        }
        state.quantization_defined[usize(index)] = true;
        state.quantization_wide[usize(index)]    = precision != 0;
    }
    return Ok(empty {});
}

auto parse_huffman(State& state, Segment segment) -> JpegResult<empty> {
    auto data = segment.payload;
    if (data.is_empty()) return Err(Error::InvalidData().at(segment.offset));
    for (usize offset {}; offset < data.len();) {
        if (data.len() - offset < usize(17)) return Err(Error::InvalidData().at(segment.offset));
        auto info     = value(data, offset++);
        auto category = info >> 4;
        auto index    = info & 15;
        if (category > 1 || index >= 4) return Err(Error::InvalidData().at(segment.offset));
        auto     lengths      = subspan(data, offset, usize(16));
        unsigned symbol_count = 0;
        for (auto count : lengths) symbol_count += count.to_primitive();
        offset += usize(16);
        if (symbol_count == 0 || symbol_count > 256 || data.len() - offset < usize(symbol_count))
            return Err(Error::InvalidData().at(segment.offset));
        auto table = make_huffman(lengths, subspan(data, offset, usize(symbol_count)));
        if (table.is_err()) return Err(rstd::move(table.unwrap_err()).at(segment.offset));
        state.tables[usize(category)][usize(index)]          = table.unwrap();
        state.huffman_defined[usize(category)][usize(index)] = true;
        offset += usize(symbol_count);
    }
    return Ok(empty {});
}

auto component_index(const Frame& frame, unsigned id) noexcept -> unsigned {
    for (unsigned i = 0; i < frame.count; ++i)
        if (frame.components[usize(i)].id == id) return i;
    return frame.count;
}

auto parse_scan(State& state, Segment segment) -> JpegResult<empty> {
    const auto& frame = state.frame;
    auto        bytes = segment.payload;
    if (frame.count == 0 || bytes.is_empty()) return Err(Error::InvalidData().at(segment.offset));
    auto count = value(bytes, usize());
    if (count == 0 || count > frame.count || bytes.len() != usize(4 + 2 * count))
        return Err(Error::InvalidData().at(segment.offset));

    Scan scan;
    scan.count              = count;
    unsigned component_mask = 0;
    unsigned blocks_per_mcu = 0;
    for (unsigned i = 0; i < count; ++i) {
        auto start  = usize(1 + 2 * i);
        auto index  = component_index(frame, value(bytes, start));
        auto tables = value(bytes, start + usize(1));
        auto dc     = tables >> 4;
        auto ac     = tables & 15;
        if (index == frame.count || (component_mask & (1u << index)) != 0 || dc >= 4 || ac >= 4)
            return Err(Error::InvalidData().at(segment.offset));
        auto& component = frame.components[usize(index)];
        blocks_per_mcu += component.h * component.v;
        component_mask |= 1u << index;
        scan.components[usize(i)] = { index, dc, ac };
    }
    if (count > 1 && blocks_per_mcu > 10) return Err(Error::InvalidData().at(segment.offset));
    auto start         = usize(1 + 2 * count);
    scan.ss            = value(bytes, start);
    scan.se            = value(bytes, start + usize(1));
    auto approximation = value(bytes, start + usize(2));
    scan.ah            = approximation >> 4;
    scan.al            = approximation & 15;
    state.scan         = scan;
    return Ok(empty {});
}

void parse_application(State& state, Segment segment) {
    if (state.saw_scan) return;
    state.frame.header.has_icc_profile |= segment.has_icc_profile;
    if (segment.marker == App0 && starts_with(segment.payload, "JFIF\0"_bytes)) state.jfif = true;
    if (segment.marker == App14 && segment.payload.len() >= usize(12) &&
        starts_with(segment.payload, "Adobe"_bytes))
        state.adobe_transform = Some(u8(value(segment.payload, usize(11))));
}

auto identify_color(State& state, usize offset) -> JpegResult<empty> {
    auto& frame = state.frame;
    if (frame.count == 1) {
        frame.header.color = ColorModel::Grayscale;
    } else if (frame.count == 4) {
        frame.header.color = ColorModel::Cmyk;
        if (state.adobe_transform.is_some()) {
            auto transform = *state.adobe_transform;
            if (transform != u8(0) && transform != u8(2))
                return Err(Error::Unsupported().at(offset));
            frame.header.color         = transform == u8(0) ? ColorModel::Cmyk : ColorModel::Ycck;
            frame.header.cmyk_inverted = true;
        }
    } else if (state.jfif) {
        frame.header.color = ColorModel::YCbCr;
    } else if (state.adobe_transform.is_some()) {
        auto transform = *state.adobe_transform;
        if (transform > u8(1)) return Err(Error::Unsupported().at(offset));
        frame.header.color = transform == u8(0) ? ColorModel::Rgb : ColorModel::YCbCr;
    } else {
        bool rgb = frame.components[usize(0)].id == 'R' && frame.components[usize(1)].id == 'G' &&
                   frame.components[usize(2)].id == 'B';
        frame.header.color = rgb ? ColorModel::Rgb : ColorModel::YCbCr;
    }
    return Ok(empty {});
}

auto coefficient_blocks(const Frame& frame, const Component& component, bool row_storage) -> usize {
    const auto rows =
        row_storage ? usize(frame.count == 1 ? 1u : component.v) : component.padded_rows;
    return component.block_stride * rows;
}

auto coefficients_fit(const Frame&     frame,
                      usize            maximum,
                      bool             row_storage,
                      DcOnlyComponents dc_only = {}) -> bool {
    for (unsigned i = 0; i < frame.count; ++i) {
        const auto count = coefficient_blocks(frame, frame.components[usize(i)], row_storage);
        const auto stride =
            dc_only.contains(i) ? usize(sizeof(rstd::int32_t)) : usize(sizeof(Block));
        if (count > maximum / stride) return false;
        maximum -= count * stride;
    }
    return true;
}

auto allocate_ac_masks(Frame& frame, usize max_bytes) -> JpegResult<usize> {
    usize count {};
    for (unsigned i = 0; i < frame.count; ++i) {
        auto& component          = frame.components[usize(i)];
        component.ac_mask_offset = count;
        count += coefficient_blocks(frame, component, false);
    }
    const auto mask_size = usize(sizeof(AcMask));
    const auto limit     = max_bytes / mask_size;
    if (count > limit) return Err(Error::LimitExceeded());
    DecodeBuffer<AcMask> masks(frame.working.clone());
    if (masks.try_reserve_exact(count).is_err()) return Err(Error::Allocation());
    if (masks.capacity() > limit) return Err(Error::LimitExceeded());
    masks.resize(count, AcMask {});
    frame.ac_masks = rstd::move(masks);
    return Ok(frame.ac_masks.capacity() * mask_size);
}

} // namespace

auto allocate_coefficients(Frame& frame, usize maximum, bool row_storage, DcOnlyComponents dc_only)
    -> JpegResult<empty> {
    if (! coefficients_fit(frame, maximum, row_storage, dc_only))
        return Err(Error::LimitExceeded());
    for (unsigned i = 0; i < frame.count; ++i) {
        auto&      component = frame.components[usize(i)];
        const auto count     = coefficient_blocks(frame, component, row_storage);
        const auto reserve   = [&]<typename T>(DecodeBuffer<T>& values) -> bool {
            values = DecodeBuffer<T>(frame.working.clone());
            if (values.try_reserve_exact(count).is_err()) return false;
            values.resize(count, T {});
            return true;
        };
        if (dc_only.contains(i)) {
            component.coefficients.replace_Dc();
            if (! reserve(component.coefficients.as_Dc().values)) return Err(Error::Allocation());
        } else {
            if (! reserve(component.coefficients.as_Blocks().values))
                return Err(Error::Allocation());
        }
        for (usize k {}; k < usize(64); ++k) component.progression[k] = -1;
    }
    return Ok(empty {});
}
auto read_until_scan(State& state, Input& input, Option<usize> input_limit_without_masks)
    -> JpegResult<bool> {
    for (;;) {
        auto read = next_segment(input, state, input_limit_without_masks);
        if (read.is_err()) return Err(read.unwrap_err());
        state.position            = input.position();
        auto              segment = read.unwrap();
        JpegResult<empty> parsed  = Ok(empty {});
        switch (segment.marker) {
        case SofBaseline: parsed = parse_frame(state.frame, segment, Mode::Baseline); break;
        case SofExtended:
            parsed = parse_frame(state.frame, segment, Mode::ExtendedSequential);
            break;
        case SofProgressive: parsed = parse_frame(state.frame, segment, Mode::Progressive); break;
        case Dqt: parsed = parse_quantization(state, segment); break;
        case Dht: parsed = parse_huffman(state, segment); break;
        case Dri:
            if (segment.payload.len() != usize(2))
                return Err(Error::InvalidData().at(segment.offset));
            state.restart_interval = be16(segment.payload, usize());
            break;
        case Eoi:
            if (! state.saw_scan) return Err(Error::InvalidData().at(segment.offset));
            return Ok(false);
        case Sos: {
            auto scan = parse_scan(state, segment);
            if (scan.is_err()) return Err(scan.unwrap_err());
            if (! state.saw_scan) {
                auto color = identify_color(state, segment.offset);
                if (color.is_err()) return Err(color.unwrap_err());
            }
            state.saw_scan = true;
            return Ok(true);
        }
        case Tem:
        case Com: break;
        default:
            if (segment.marker >= App0 && segment.marker <= App15) {
                parse_application(state, segment);
                break;
            }
            if ((segment.marker >= SofBaseline && segment.marker <= 0xcf) ||
                segment.marker == Dnl || segment.marker == Dhp || segment.marker == Exp)
                return Err(Error::Unsupported().at(segment.offset));
            return Err(Error::InvalidData().at(segment.offset));
        }
        if (parsed.is_err()) return Err(parsed.unwrap_err());
    }
}

auto read_header(State& state, Input& input) -> JpegResult<empty> {
    auto bytes = input.take(usize(2));
    if (bytes.is_err()) return Err(bytes.unwrap_err());
    if (! matches_signature(bytes.unwrap())) return Err(Error::InvalidData());
    auto scan = read_until_scan(state, input);
    if (scan.is_err()) return Err(scan.unwrap_err());
    return Ok(empty {});
}

auto coefficient_bytes(const Frame& frame) noexcept -> usize {
    auto bytes = frame.ac_masks.capacity() * usize(sizeof(AcMask));
    for (unsigned c = 0; c < frame.count; ++c)
        bytes += frame.components[usize(c)].coefficients.bytes();
    return bytes;
}

auto latch_quantization(State& state) -> JpegResult<empty> {
    for (unsigned i = 0; i < state.scan.count; ++i) {
        auto& component = state.frame.components[usize(state.scan.components[usize(i)].index)];
        if (component.quant_set) continue;
        auto index = component.quant_table;
        if (! state.quantization_defined[usize(index)] ||
            (state.frame.header.mode == Mode::Baseline && state.quantization_wide[usize(index)]))
            return Err(Error::InvalidData().at(state.position));
        component.quantization = state.quantization_tables[usize(index)];
        component.quant_set    = true;
    }
    return Ok(empty {});
}
Decoder::Decoder(Decoder&& other) noexcept
    : input_(other.input_),
      state_(rstd::move(other.state_)),
      consumed_(rstd::exchange(other.consumed_, true)) {
}

auto Decoder::operator=(Decoder&& other) noexcept -> Decoder& {
    if (this != &other) {
        input_    = other.input_;
        state_    = rstd::move(other.state_);
        consumed_ = rstd::exchange(other.consumed_, true);
    }
    return *this;
}

auto matches_signature(slice<u8> prefix) noexcept -> bool {
    return prefix.len() >= usize(2) && be16(prefix, usize()) == 0xffd8;
}

auto Decoder::open(slice<u8> input, DecodeLimits limits) -> JpegResult<Decoder> {
    if (input.len() > limits.max_input_bytes) return Err(Error::LimitExceeded());
    Decoder decoder(input, rstd::move(limits));
    Input   bytes(input);
    auto    headers = read_header(decoder.state_, bytes);
    if (headers.is_err()) return Err(headers.unwrap_err());
    return Ok(rstd::move(decoder));
}

auto Decoder::decode() && -> JpegResult<Image> {
    if (consumed_) return Err(Error::InvalidState());
    consumed_ = true;
    Input bytes(input_, state_.position);
    return decode_frame(state_, bytes);
}

auto decode_coefficients(State& state, Input& input, Option<usize> max_working_bytes, bool dc_only)
    -> JpegResult<usize> {
    const auto&      limits = state.limits;
    auto&            frame  = state.frame;
    DcOnlyComponents compact;
    if (dc_only)
        for (unsigned i = 0; i < frame.count; ++i) compact.add(i);
    const auto working_budget = max_working_bytes.unwrap_or(usize::MAX);
    auto       allocated      = allocate_coefficients(
        frame,
        rstd::min(limits.max_coefficient_bytes, working_budget - input.buffer_bytes()),
        false,
        compact);
    if (allocated.is_err()) return Err(allocated.unwrap_err());
    const auto coefficients       = coefficient_bytes(frame);
    const auto after_coefficients = working_budget - coefficients;
    const auto input_limit_without_masks =
        max_working_bytes.is_some() ? Some(usize(after_coefficients)) : None<usize>();
    if (input_limit_without_masks.is_some()) {
        auto input_limit = input.set_buffer_limit(after_coefficients);
        if (input_limit.is_err()) return Err(input_limit.unwrap_err());
    }
    auto decoded = [&]() -> JpegResult<empty> {
        bool try_ac_masks = frame.header.mode == Mode::Progressive;
        for (;;) {
            auto quantization = latch_quantization(state);
            if (quantization.is_err()) return quantization;
            if (try_ac_masks && state.scan.ss != 0) {
                try_ac_masks = false;
                auto space   = limits.max_coefficient_bytes.saturating_sub(coefficients);
                if (max_working_bytes.is_some()) {
                    constexpr auto max_payload = usize(u16::MAX.to_primitive() - 2);
                    // Optional masks can leave room for a later segment to grow the reader buffer.
                    const auto input_space =
                        dc_only ? input.buffer_bytes()
                                : rstd::cmp::max(input.buffer_bytes(),
                                                 rstd::min(max_payload, limits.max_input_bytes));
                    space = rstd::min(space, after_coefficients.saturating_sub(input_space));
                }
                auto masks = allocate_ac_masks(frame, space);
                // DC storage has no AC values from which to reconstruct the refinement positions.
                if (masks.is_err()) {
                    if (dc_only) return Err(masks.unwrap_err().at(input.position()));
                } else if (max_working_bytes.is_some()) {
                    auto limited = input.set_buffer_limit(after_coefficients - masks.unwrap());
                    if (limited.is_err()) {
                        if (dc_only) return Err(limited.unwrap_err());
                        frame.ac_masks = {};
                    }
                }
            }
            auto scan = decode_scan(state, input);
            if (scan.is_err()) return scan;
            auto next = read_until_scan(state, input, input_limit_without_masks);
            if (next.is_err()) return Err(next.unwrap_err());
            if (! next.unwrap()) return Ok(empty {});
        }
    }();
    if (! frame.ac_masks.is_empty()) {
        frame.ac_masks = {};
        if (max_working_bytes.is_some()) {
            auto restored = input.set_buffer_limit(after_coefficients);
            if (restored.is_err() && decoded.is_ok()) return Err(restored.unwrap_err());
        }
    }
    if (decoded.is_err()) return Err(decoded.unwrap_err());
    if (limits.require_eof) {
        auto end = input.require_eof();
        if (end.is_err()) return Err(end.unwrap_err());
    }
    for (unsigned i = 0; i < frame.count; ++i)
        if (frame.components[usize(i)].progression[usize()] < 0)
            return Err(Error::InvalidData().at(state.position));
    return Ok(max_working_bytes.is_some() ? after_coefficients - input.buffer_bytes() : usize::MAX);
}

auto decode_frame(State&          state,
                  Input&          input,
                  Option<usize>   max_working_bytes,
                  SharedAllocator output) -> JpegResult<Image> {
    const auto& limits = state.limits;
    auto&       frame  = state.frame;
    if (max_working_bytes.is_none() && frame.mcu_rows > usize(1) &&
        ScanReader::supports_rows(state)) {
        // Full decode still applies the coefficient limit to the full-frame layout.
        if (! coefficients_fit(frame, limits.max_coefficient_bytes, false))
            return Err(Error::LimitExceeded());
        return decode_baseline_rows(state, input, rstd::move(output));
    }
    const auto render_budget =
        rstd_try(decode_coefficients(state, input, max_working_bytes, false));
    auto pixels = render(frame, limits.max_output_bytes, render_budget, rstd::move(output));
    if (pixels.is_err()) return Err(pixels.unwrap_err());
    return Ok(Image { frame.header, pixels.unwrap() });
}

auto decode(slice<u8> input, DecodeLimits limits) -> JpegResult<Image> {
    auto opened = Decoder::open(input, limits);
    if (opened.is_err()) return Err(opened.unwrap_err());
    return rstd::move(opened.unwrap()).decode();
}
} // namespace lijpeg
