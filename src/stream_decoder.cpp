module lijpeg;
import :decode_common;
import :entropy;
import :input;
import :render;
import :state;
import :stream_decoder;

using namespace rstd::prelude;

namespace lijpeg
{
namespace
{
class RowSession {
    State&               state_;
    Input&               input_;
    ScanReader           scan_;
    Option<BandRenderer> bands_;
    Option<usize>        working_limit_;
    usize                output_row_ {};
    unsigned             block_size_;

    RowSession(State&        state,
               Input&        input,
               ScanReader    scan,
               unsigned      block_size,
               Option<usize> working_limit)
        : state_(state),
          input_(input),
          scan_(rstd::move(scan)),
          working_limit_(working_limit),
          block_size_(block_size) {}

    auto limit_input(usize retained) -> JpegResult<empty> {
        if (working_limit_.is_none()) return Ok(empty {});
        return input_.set_buffer_limit(*working_limit_ - retained);
    }

public:
    static auto open(State&        state,
                     Input&        input,
                     usize         coefficient_limit,
                     unsigned      block_size,
                     Option<usize> working_limit) -> JpegResult<RowSession> {
        auto quantization = latch_quantization(state);
        if (quantization.is_err()) return Err(quantization.unwrap_err());
        const auto remaining = working_limit.unwrap_or(usize::MAX) - input.buffer_bytes();
        auto       allocated =
            allocate_coefficients(state.frame, rstd::min(coefficient_limit, remaining), true);
        if (allocated.is_err()) {
            auto error = allocated.unwrap_err();
            if (working_limit.is_some()) return Err(rstd::move(error).at(input.position()));
            return Err(rstd::move(error));
        }
        if (working_limit.is_some()) {
            auto limited = input.set_buffer_limit(*working_limit - coefficient_bytes(state.frame));
            if (limited.is_err()) return Err(limited.unwrap_err());
        }
        auto opened = ScanReader::open(state, input, true);
        if (opened.is_err()) return Err(opened.unwrap_err());
        return Ok(RowSession(state, input, opened.unwrap(), block_size, working_limit));
    }

    auto output_row() const noexcept -> usize { return output_row_; }

    auto sample_bytes() const noexcept -> usize {
        return bands_.is_some() ? bands_->buffer_bytes() : usize();
    }

    auto prepare_output() -> JpegResult<empty> {
        if (bands_.is_some()) return Ok(empty {});
        const auto coefficients = coefficient_bytes(state_.frame);
        const auto remaining =
            working_limit_.unwrap_or(usize::MAX) - input_.buffer_bytes() - coefficients;
        auto allocated = BandRenderer::make(state_.frame, block_size_, remaining);
        if (allocated.is_err()) {
            auto error = allocated.unwrap_err();
            if (working_limit_.is_some()) return Err(rstd::move(error).at(input_.position()));
            return Err(rstd::move(error));
        }
        bands_ = Some(allocated.unwrap());
        return limit_input(coefficients + bands_->buffer_bytes());
    }

    auto read_row(mut_ref<u8[]> output) -> JpegResult<empty> {
        const auto current = output_row_ / bands_->rows_per_band();
        const auto required =
            rstd::min(current + usize(bands_->needs_next_band() ? 1 : 0), scan_.rows() - usize(1));
        while (scan_.rows_read() <= required) {
            const auto band = scan_.rows_read();
            auto       read = scan_.read_row();
            if (read.is_err()) return read;
            bands_->push(state_.frame, band);
        }
        bands_->render_row(state_.frame, output_row_, output);
        ++output_row_;
        return Ok(empty {});
    }

    auto finish(bool require_eof) -> JpegResult<empty> {
        bands_           = None();
        auto input_limit = limit_input(coefficient_bytes(state_.frame));
        if (input_limit.is_err()) return input_limit;
        while (scan_.rows_read() < scan_.rows()) {
            auto read = scan_.read_row();
            if (read.is_err()) return read;
        }
        auto done = scan_.finish();
        if (done.is_err()) return done;
        for (unsigned c = 0; c < state_.frame.count; ++c)
            state_.frame.components[usize(c)].blocks = {};
        input_limit = limit_input(usize());
        if (input_limit.is_err()) return input_limit;
        auto next = read_until_scan(state_, input_);
        if (next.is_err()) return Err(next.unwrap_err());
        if (next.unwrap()) return Err(Error::InvalidData().at(input_.position()));
        if (require_eof) return input_.require_eof();
        return Ok(empty {});
    }
};
} // namespace

auto decode_baseline_rows(State& state, Input& input, DecodeLimits limits, SharedAllocator output)
    -> JpegResult<Image> {
    auto opened = RowSession::open(state, input, limits.max_coefficient_bytes, 8, None());
    if (opened.is_err()) return Err(opened.unwrap_err());
    auto rows      = opened.unwrap();
    auto allocated = [&]() -> JpegResult<licolor::PixelBuffer> {
        auto pixels =
            make_pixel_buffer(state.frame.header, limits.max_output_bytes, rstd::move(output));
        if (pixels.is_err()) return Err(pixels.unwrap_err());
        auto prepared = rows.prepare_output();
        if (prepared.is_err()) return Err(prepared.unwrap_err());
        return pixels;
    }();
    if (allocated.is_err()) {
        // Whole-frame decode reports scan errors before output allocation errors.
        auto finished = rows.finish(limits.require_eof);
        if (finished.is_err()) return Err(finished.unwrap_err());
        return Err(allocated.unwrap_err());
    }

    auto pixels = allocated.unwrap();
    auto view   = pixels.view_mut();
    for (usize y {}; y < usize(view.height.to_primitive()); ++y) {
        auto row  = view.bytes.subslice(y * view.stride, view.stride);
        auto read = rows.read_row(row);
        if (read.is_err()) return Err(read.unwrap_err());
    }
    auto finished = rows.finish(limits.require_eof);
    if (finished.is_err()) return Err(finished.unwrap_err());
    return Ok(Image { state.frame.header, rstd::move(pixels) });
}

struct StreamDecoderState {
    Input              input;
    State              state;
    DecodeLimits       limits;
    usize              max_working_bytes;
    Option<RowSession> rows;
    unsigned           block_size          = 8;
    bool               failed              = false;
    bool               complete            = false;
    bool               full_working_budget = false;

    StreamDecoderState(Box<dyn<rstd::io::Read>, rstd::alloc::SharedAllocator> reader,
                       DecodeLimits                                           limits,
                       usize                                                  max_working_bytes,
                       SharedAllocator                                        working)
        : input(rstd::move(reader), limits.max_input_bytes, max_working_bytes, working.clone()),
          limits(limits),
          max_working_bytes(max_working_bytes) {
        state.frame.working = rstd::move(working);
    }

    auto supports_rows() const noexcept -> bool { return ScanReader::supports_rows(state); }

    auto output_info() const noexcept -> Header {
        auto header   = state.frame.header;
        header.width  = scaled_dimension(header.width, block_size);
        header.height = scaled_dimension(header.height, block_size);
        return header;
    }

    auto buffer_usage() const noexcept -> BufferUsage {
        return { input.buffer_bytes(),
                 coefficient_bytes(state.frame),
                 rows.is_some() ? rows->sample_bytes() : usize() };
    }

    auto prepare_rows() -> JpegResult<empty> {
        if (rows.is_some()) return Ok(empty {});
        auto opened = RowSession::open(
            state, input, limits.max_coefficient_bytes, block_size, Some(max_working_bytes));
        if (opened.is_err()) return Err(opened.unwrap_err());
        rows = Some(opened.unwrap());
        return Ok(empty {});
    }

    auto read_row(mut_ref<u8[]> output) -> JpegResult<empty> {
        auto prepared = prepare_rows();
        if (prepared.is_err()) return prepared;
        auto buffered = rows->prepare_output();
        if (buffered.is_err()) return buffered;
        return rows->read_row(output);
    }

    auto finish() -> JpegResult<empty> {
        auto prepared = prepare_rows();
        if (prepared.is_err()) return prepared;
        auto finished = rows->finish(limits.require_eof);
        rows          = None();
        complete      = finished.is_ok();
        return finished;
    }
};

StreamDecoder::StreamDecoder(Storage state) noexcept: state_(Some(rstd::move(state))) {
}

StreamDecoder::StreamDecoder(StreamDecoder&& other) noexcept: state_(other.state_.take()) {
}

auto StreamDecoder::operator=(StreamDecoder&& other) noexcept -> StreamDecoder& {
    if (this != &other) state_ = other.state_.take();
    return *this;
}

StreamDecoder::~StreamDecoder() = default;

auto StreamDecoder::open(Box<dyn<rstd::io::Read>, rstd::alloc::SharedAllocator> input,
                         DecodeLimits                                           limits,
                         usize                                                  max_working_bytes,
                         SharedAllocator working) -> JpegResult<StreamDecoder> {
    if (limits.account_fixed_working_bytes) {
        const auto state_bytes = usize(sizeof(StreamDecoderState));
        if (state_bytes > max_working_bytes) return Err(Error::LimitExceeded());
        max_working_bytes -= state_bytes;
    }
    auto control   = working.clone();
    auto allocated = Storage::try_make_in(
        rstd::move(control), rstd::move(input), limits, max_working_bytes, rstd::move(working));
    if (allocated.is_err()) return Err(Error::Allocation());
    auto state  = allocated.unwrap();
    auto header = read_header(state->state, state->input);
    if (header.is_err()) return Err(header.unwrap_err());
    return Ok(StreamDecoder(rstd::move(state)));
}

auto StreamDecoder::info() const& noexcept -> const Header& {
    static constexpr Header empty_header {};
    return state_.is_some() ? (*state_)->state.frame.header : empty_header;
}

auto StreamDecoder::supports_rows() const noexcept -> bool {
    return state_.is_some() && (*state_)->supports_rows();
}

auto StreamDecoder::set_scale(Scale scale) -> JpegResult<empty> {
    if (state_.is_none() || (*state_)->failed || (*state_)->complete || (*state_)->rows.is_some())
        return Err(Error::InvalidState());
    switch (scale) {
    case Scale::Full:
    case Scale::Half:
    case Scale::Quarter:
    case Scale::Eighth: break;
    default: return Err(Error::Unsupported());
    }
    if (scale != Scale::Full && ! (*state_)->supports_rows()) return Err(Error::Unsupported());
    (*state_)->block_size = 8 / static_cast<unsigned>(scale);
    return Ok(empty {});
}

auto StreamDecoder::output_info() const noexcept -> Header {
    return state_.is_some() ? (*state_)->output_info() : Header {};
}

auto StreamDecoder::buffer_usage() const noexcept -> BufferUsage {
    return state_.is_some() ? (*state_)->buffer_usage() : BufferUsage {};
}

auto StreamDecoder::reserve_working_bytes(usize bytes) -> JpegResult<empty> {
    if (state_.is_none() || (*state_)->failed || (*state_)->complete || (*state_)->rows.is_some())
        return Err(Error::InvalidState());
    auto& state = **state_;
    if (bytes > state.max_working_bytes)
        return Err(Error::LimitExceeded().at(state.input.position()));
    auto limit       = state.max_working_bytes - bytes;
    auto input_limit = state.input.set_buffer_limit(limit);
    if (input_limit.is_err()) return input_limit;
    state.max_working_bytes   = limit;
    state.full_working_budget = true;
    return Ok(empty {});
}

auto StreamDecoder::read_row(mut_ref<u8[]> output) -> JpegResult<empty> {
    if (state_.is_none() || (*state_)->failed || (*state_)->complete)
        return Err(Error::InvalidState());
    auto& state = **state_;
    if (! state.supports_rows()) return Err(Error::Unsupported());
    const auto header = state.output_info();
    if (state.rows.is_some() && state.rows->output_row() >= usize(header.height.to_primitive()))
        return Err(Error::InvalidState());
    if (output.len() !=
        usize(header.width.to_primitive()) * licolor::pixel_bytes(header.pixel_format()))
        return Err(Error::InvalidData());
    auto read = state.read_row(output);
    if (read.is_err()) state.failed = true;
    return read;
}

auto StreamDecoder::finish() -> JpegResult<empty> {
    if (state_.is_none() || (*state_)->failed) return Err(Error::InvalidState());
    if ((*state_)->complete) return Ok(empty {});
    if (! (*state_)->supports_rows()) return Err(Error::Unsupported());
    auto finished = (*state_)->finish();
    if (finished.is_err()) (*state_)->failed = true;
    return finished;
}

auto StreamDecoder::decode(SharedAllocator output) && -> JpegResult<Image> {
    if (state_.is_none() || (*state_)->failed || (*state_)->complete || (*state_)->rows.is_some())
        return Err(Error::InvalidState());
    if ((*state_)->block_size != 8) return Err(Error::Unsupported());
    auto& state    = **state_;
    state.complete = true;
    auto working = state.full_working_budget ? Some(usize(state.max_working_bytes)) : None<usize>();
    return decode_frame(state.state, state.input, state.limits, working, rstd::move(output));
}
} // namespace lijpeg
