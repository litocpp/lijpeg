export module lijpeg:encoder;
export import :types;

using namespace rstd::prelude;

export namespace lijpeg
{
enum class AlphaMode
{
    RequireOpaque,
    Ignore
};

struct EncodeOptions {
    unsigned  quality = 85;
    usize     max_output_bytes { 256 * 1024 * 1024 };
    AlphaMode alpha = AlphaMode::RequireOpaque;
};

// Writes baseline JFIF (4:2:0) from RGB8 or straight RGBA8. Quality ranges from 1 to 100.
// The sink may contain a partial stream on error. A successful encode flushes it.
auto encode(licolor::PixelView            pixels,
            mut_ref<dyn<rstd::io::Write>> sink,
            EncodeOptions                 options = {}) -> JpegResult<empty>;
} // namespace lijpeg
