module lijpeg:entropy;
import :input;
import :state;
import :types;
import :entropy_tables;

using namespace rstd::prelude;

namespace lijpeg
{
class EntropyReader {
    mut_ref<Input> input_;
    Option<Error>  error_;
    rstd::uint64_t word_ {};
    unsigned       remaining_ {}, stuffed_ {};

    auto peek(usize ahead, unsigned& value) -> bool;
    auto refill(unsigned required) -> bool;
    auto leading(unsigned length) const noexcept -> unsigned;
    auto discard_padding() noexcept -> bool;

public:
    explicit EntropyReader(Input& input): input_(mut_ref<Input>::from_ref(input)) {}

    auto position() const noexcept -> usize;
    auto take_error() -> Error;
    auto bit(unsigned& value) -> bool;
    auto bits(unsigned length, unsigned& value) -> bool;
    auto magnitude(unsigned length, rstd::int32_t& value) -> bool;
    template<typename Table>
    auto symbol(const Table& table, unsigned& symbol) -> bool;
    auto restart(unsigned expected) -> bool;
    auto finish() -> bool;
};

class ScanReader {
    struct AcBand {
        unsigned start, end, quantum;
        AcMask   mask;
    };

    mut_ref<State>                       state_;
    EntropyReader                        input_;
    usize                                columns_, rows_, rows_read_ {};
    array<rstd::int32_t, max_components> dc_predictors_ {};
    unsigned                             eob_blocks_ = 0, next_restart_ = 0, interval_remaining_;
    Option<array<HuffmanTable::PrefixTable, 4>> ac_prefixes_;
    bool                                        row_storage_, failed_ = false, finished_ = false;
    bool                                        dc_only_ = false;

    ScanReader(State& state, Input& input, bool row_storage, bool dc_only);
    template<typename Coefficient, typename Table>
    auto read_sequential_block(Coefficient&        block,
                               const HuffmanTable& dc_table,
                               const Table&        ac_table,
                               rstd::int32_t&      predictor) -> bool;
    template<bool Direct, bool DcOnly = false>
    auto read_sequential_mcu(usize x, usize y) -> bool;
    auto dc(rstd::int32_t& coefficient, const ScanComponent& entry) -> bool;
    auto eob_run(unsigned length) -> bool;
    template<bool Indexed>
    auto ac_first(Block& block, const HuffmanTable& table, const AcBand& band, AcMask& mask)
        -> bool;
    auto refine(rstd::int32_t& coefficient, unsigned quantum) -> bool;
    template<bool Indexed>
    auto refine_rest(Block& block, unsigned start, unsigned end, unsigned quantum, AcMask active)
        -> bool;
    template<bool Indexed>
    auto ac_refine(Block& block, const HuffmanTable& table, const AcBand& band, AcMask& mask)
        -> bool;
    auto read_dc_block(Component& component, const ScanComponent& entry, usize x, usize y) -> bool;
    auto read_dc_mcu(usize x, usize y) -> bool;

public:
    ScanReader(const ScanReader&)                    = delete;
    auto operator=(const ScanReader&) -> ScanReader& = delete;
    ScanReader(ScanReader&&)                         = default;
    auto operator=(ScanReader&&) -> ScanReader&      = default;

    static auto supports_rows(const State& state) noexcept -> bool;
    static auto open(State& state, Input& input, bool row_storage = false)
        -> JpegResult<ScanReader>;
    auto read_row() -> JpegResult<empty>;
    auto finish() -> JpegResult<empty>;
    auto rows() const noexcept -> usize { return rows_; }
    auto rows_read() const noexcept -> usize { return rows_read_; }
};

auto decode_scan(State& state, Input& input) -> JpegResult<empty>;
} // namespace lijpeg
