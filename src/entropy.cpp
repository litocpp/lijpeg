module lijpeg;
import :entropy;
import :state;
import :types;
import :entropy_tables;

using namespace rstd::prelude;

namespace lijpeg
{
namespace
{
class EntropyReader {
    slice<u8> input_;
    usize     position_;
    unsigned  byte_ = 0, remaining_ = 0;
    bool      truncated_ = false;

    auto refill() -> bool {
        if (position_ >= input_.len()) {
            truncated_ = true;
            return false;
        }
        unsigned value = input_[position_].to_primitive();
        if (value == 0xff) {
            auto next = position_ + usize(1);
            if (next == input_.len()) {
                truncated_ = true;
                return false;
            }
            if (input_[next] != u8(0)) return false;
            position_ = next;
        }
        ++position_;
        byte_      = value;
        remaining_ = 8;
        return true;
    }

    auto marker(unsigned& value, usize& end) -> bool {
        auto mask = (1u << remaining_) - 1;
        if ((byte_ & mask) != mask) return false;
        remaining_ = 0;
        end        = position_;
        while (end < input_.len() && input_[end] == u8(0xff)) ++end;
        if (end == input_.len()) {
            truncated_ = true;
            return false;
        }
        if (end == position_ || input_[end] == u8(0)) return false;
        value = input_[end].to_primitive();
        ++end;
        return true;
    }

public:
    EntropyReader(slice<u8> input, usize position): input_(input), position_(position) {}

    auto position() const noexcept -> usize { return position_; }
    auto error() const noexcept -> Error {
        if (truncated_) return Error::UnexpectedEof().at(position_);
        return Error::InvalidData().at(position_);
    }

    auto bit(unsigned& value) -> bool {
        if (remaining_ == 0 && ! refill()) return false;
        value = (byte_ >> --remaining_) & 1u;
        return true;
    }

    auto bits(unsigned length, unsigned& value) -> bool {
        value = 0;
        for (unsigned index = 0; index < length; ++index) {
            unsigned digit;
            if (! bit(digit)) return false;
            value = (value << 1) | digit;
        }
        return true;
    }

    auto magnitude(unsigned length, rstd::int32_t& value) -> bool {
        unsigned raw;
        if (! bits(length, raw)) return false;
        value = static_cast<rstd::int32_t>(raw);
        if (length != 0 && raw < (1u << (length - 1)))
            value -= static_cast<rstd::int32_t>((1u << length) - 1);
        return true;
    }

    auto symbol(const HuffmanTable& table, unsigned& symbol) -> bool {
        unsigned code = 0;
        for (unsigned length = 1; length <= table.max_length(); ++length) {
            unsigned digit;
            if (! bit(digit)) return false;
            code       = (code << 1) | digit;
            auto value = table.lookup(length, code);
            if (value.is_some()) {
                symbol = value.unwrap().to_primitive();
                return true;
            }
        }
        return false;
    }

    auto restart(unsigned expected) -> bool {
        unsigned code;
        usize    end;
        if (! marker(code, end) || code != 0xd0 + expected) return false;
        position_ = end;
        return true;
    }

    auto finish() -> bool {
        unsigned code;
        usize    end;
        return marker(code, end) && ! (code >= 0xd0 && code <= 0xd7);
    }
};

auto assign_coefficient(rstd::int32_t& value, rstd::int64_t next) noexcept -> bool {
    constexpr rstd::int64_t max = 2147483647;
    if (next < -max - 1 || next > max) return false;
    value = static_cast<rstd::int32_t>(next);
    return true;
}

class ScanReader {
    State&        state_;
    EntropyReader input_;
    rstd::int32_t dc_predictors_[max_components] {};
    unsigned      eob_blocks_   = 0;
    unsigned      next_restart_ = 0;

    auto dc(Block& block, const ScanComponent& entry) -> bool {
        auto& coefficient = block[usize(0)];
        auto  quantum     = 1u << state_.scan.al;
        if (state_.scan.ah != 0) {
            unsigned correction;
            if (! input_.bit(correction)) return false;
            // DC refinement appends the bit to the signed value's low bits.
            return assign_coefficient(coefficient,
                                      rstd::int64_t(coefficient) + correction * quantum);
        }

        unsigned      length;
        rstd::int32_t delta;
        auto&         predictor = dc_predictors_[entry.index];
        if (! input_.symbol(state_.tables[0][entry.dc], length) || length > 11 ||
            ! input_.magnitude(length, delta) ||
            ! assign_coefficient(predictor, rstd::int64_t(predictor) + delta))
            return false;
        return assign_coefficient(coefficient, rstd::int64_t(predictor) * quantum);
    }

    auto eob_run(unsigned length) -> bool {
        unsigned extra;
        if (! input_.bits(length, extra)) return false;
        eob_blocks_ = (1u << length) + extra;
        return true;
    }

    auto ac_first(Block& block, const ScanComponent& entry, unsigned start, unsigned end) -> bool {
        if (eob_blocks_ != 0) {
            --eob_blocks_;
            return true;
        }

        auto progressive = state_.frame.header.mode == Mode::Progressive;
        auto quantum     = 1u << state_.scan.al;
        for (auto index = start; index <= end;) {
            unsigned symbol;
            if (! input_.symbol(state_.tables[1][entry.ac], symbol)) return false;
            auto zeros  = symbol >> 4;
            auto length = symbol & 15u;
            if (length == 0 && zeros == 15) {
                if (end + 1 - index < 16) return false;
                index += 16;
            } else if (length == 0) {
                if (! progressive) return zeros == 0;
                if (! eob_run(zeros)) return false;
                --eob_blocks_;
                return true;
            } else {
                if (length > 10 || zeros > end - index) return false;
                index += zeros;
                rstd::int32_t value;
                if (! input_.magnitude(length, value) ||
                    ! assign_coefficient(block[usize(zigzag[index])],
                                         rstd::int64_t(value) * quantum))
                    return false;
                ++index;
            }
        }
        return true;
    }

    auto refine(rstd::int32_t& coefficient, unsigned quantum) -> bool {
        unsigned correction;
        if (! input_.bit(correction)) return false;
        if (correction == 0) return true;
        rstd::int64_t value     = coefficient;
        const auto    magnitude = value < 0 ? -value : value;
        if ((magnitude & quantum) != 0) return true;
        return assign_coefficient(
            coefficient, value + (value < 0 ? -rstd::int64_t(quantum) : rstd::int64_t(quantum)));
    }

    auto refine_rest(Block& block, unsigned start, unsigned end, unsigned quantum) -> bool {
        for (auto index = start; index <= end; ++index) {
            auto& coefficient = block[usize(zigzag[index])];
            if (coefficient != 0 && ! refine(coefficient, quantum)) return false;
        }
        --eob_blocks_;
        return true;
    }

    auto ac_refine(Block& block, const ScanComponent& entry) -> bool {
        auto quantum = 1u << state_.scan.al;
        auto end     = state_.scan.se;
        if (eob_blocks_ != 0) return refine_rest(block, state_.scan.ss, end, quantum);

        for (auto index = state_.scan.ss; index <= end;) {
            unsigned symbol;
            if (! input_.symbol(state_.tables[1][entry.ac], symbol)) return false;
            auto zeros  = symbol >> 4;
            auto length = symbol & 15u;
            if (length == 0 && zeros != 15) {
                if (! eob_run(zeros)) return false;
                return refine_rest(block, index, end, quantum);
            }

            rstd::int32_t value = 0;
            if (length != 0) {
                unsigned sign;
                if (length != 1 || ! input_.bit(sign)) return false;
                auto step = static_cast<rstd::int32_t>(quantum);
                value     = sign != 0 ? step : -step;
            }
            // The run counts zeros only. A nonzero coefficient always consumes its refinement bit.
            auto zeros_to_visit = zeros + 1;
            while (index <= end) {
                auto& coefficient = block[usize(zigzag[index++])];
                if (coefficient != 0) {
                    if (! refine(coefficient, quantum)) return false;
                } else if (--zeros_to_visit == 0) {
                    coefficient = value;
                    break;
                }
            }
            if (zeros_to_visit != 0) return false;
        }
        return true;
    }

    auto read_block(Component& component, const ScanComponent& entry, usize x, usize y) -> bool {
        auto index = y * component.block_stride + x;
        if (index >= component.blocks.len()) return false;
        auto& block = component.blocks[index];
        auto& scan  = state_.scan;
        if (state_.frame.header.mode != Mode::Progressive)
            return dc(block, entry) && ac_first(block, entry, 1, 63);
        if (scan.ss == 0) return dc(block, entry);
        if (scan.ah == 0) return ac_first(block, entry, scan.ss, scan.se);
        return ac_refine(block, entry);
    }

    auto read_mcu(usize x, usize y) -> bool {
        if (state_.scan.count == 1) {
            const auto& entry = state_.scan.components[0];
            return read_block(state_.frame.components[entry.index], entry, x, y);
        }
        for (unsigned index = 0; index < state_.scan.count; ++index) {
            const auto& entry     = state_.scan.components[index];
            auto&       component = state_.frame.components[entry.index];
            for (unsigned row = 0; row < component.v; ++row) {
                for (unsigned column = 0; column < component.h; ++column) {
                    if (! read_block(component,
                                     entry,
                                     x * usize(component.h) + usize(column),
                                     y * usize(component.v) + usize(row)))
                        return false;
                }
            }
        }
        return true;
    }

public:
    ScanReader(State& state, slice<u8> input): state_(state), input_(input, state.position) {}

    auto read() -> JpegResult<empty> {
        auto columns = state_.frame.mcu_cols;
        auto rows    = state_.frame.mcu_rows;
        if (state_.scan.count == 1) {
            const auto& component = state_.frame.components[state_.scan.components[0].index];
            columns               = component.blocks_wide;
            rows                  = component.blocks_high;
        }

        unsigned interval_remaining = state_.restart_interval;
        for (usize y {}; y < rows; ++y) {
            for (usize x {}; x < columns; ++x) {
                if (state_.restart_interval != 0 && interval_remaining == 0) {
                    if (eob_blocks_ != 0 || ! input_.restart(next_restart_))
                        return Err(input_.error());
                    next_restart_      = (next_restart_ + 1) & 7;
                    interval_remaining = state_.restart_interval;
                    for (auto& predictor : dc_predictors_) predictor = 0;
                }
                if (! read_mcu(x, y)) return Err(input_.error());
                if (state_.restart_interval != 0) --interval_remaining;
            }
        }
        if (eob_blocks_ != 0 || ! input_.finish()) return Err(input_.error());
        state_.position = input_.position();
        return Ok(empty {});
    }
};

auto prepare_huffman_table(State& state, unsigned category, unsigned index, bool use_default)
    -> bool {
    if (state.huffman_defined[category][index]) return true;
    if (! use_default) return false;
    auto table = make_default_huffman(category, index);
    if (table.is_err()) return false;
    state.tables[category][index]          = table.unwrap();
    state.huffman_defined[category][index] = true;
    return true;
}

auto prepare_scan(State& state) -> bool {
    const auto& scan       = state.scan;
    const auto& frame      = state.frame;
    const bool  sequential = frame.header.mode != Mode::Progressive;
    if (sequential) {
        if (scan.ss != 0 || scan.se != 63 || scan.ah != 0 || scan.al != 0) return false;
    } else if (scan.ss > scan.se || scan.se > 63 || scan.al > 13 ||
               (scan.ah != 0 && scan.ah != scan.al + 1) ||
               (scan.ss == 0 ? scan.se != 0 : scan.count != 1)) {
        return false;
    }

    for (unsigned index = 0; index < scan.count; ++index) {
        const auto& entry = scan.components[index];
        if ((sequential || (scan.ss == 0 && scan.ah == 0)) &&
            ! prepare_huffman_table(state, 0, entry.dc, sequential))
            return false;
        if ((sequential || scan.ss != 0) && ! prepare_huffman_table(state, 1, entry.ac, sequential))
            return false;
        const auto& component = frame.components[entry.index];
        if (scan.ss != 0 && component.progression[usize(0)] < 0) return false;
        auto expected = scan.ah == 0 ? -1 : static_cast<int>(scan.ah);
        for (auto coefficient = scan.ss; coefficient <= scan.se; ++coefficient)
            if (component.progression[usize(coefficient)] != expected) return false;
    }
    return true;
}
} // namespace

auto decode_scan(State& state, slice<u8> input) -> JpegResult<empty> {
    if (! prepare_scan(state)) return Err(Error::InvalidData().at(state.position));
    auto decoded = ScanReader(state, input).read();
    if (decoded.is_err()) return Err(decoded.unwrap_err());
    const auto& scan = state.scan;
    for (unsigned index = 0; index < scan.count; ++index) {
        auto& component = state.frame.components[scan.components[index].index];
        for (auto coefficient = scan.ss; coefficient <= scan.se; ++coefficient)
            component.progression[usize(coefficient)] = static_cast<int>(scan.al);
    }
    return Ok(empty {});
}
} // namespace lijpeg
