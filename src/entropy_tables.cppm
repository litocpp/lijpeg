export module lijpeg:entropy_tables;
import :types;
import licompto;

using namespace rstd::prelude;

namespace lijpeg
{
using HuffmanTable = licompto::CanonicalHuffman<256>;

auto make_huffman(slice<u8> length_counts, slice<u8> symbols) -> JpegResult<HuffmanTable> {
    if (length_counts.len() != usize(16) || symbols.is_empty() || symbols.len() > usize(256))
        return Err(Error::InvalidData());

    array<unsigned, 16>  counts;
    array<unsigned, 256> values;
    for (usize index {}; index < length_counts.len(); ++index)
        counts[index] = length_counts[index].to_primitive();
    for (usize index {}; index < symbols.len(); ++index)
        values[index] = symbols[index].to_primitive();
    auto result = HuffmanTable::from_counts(
        counts.as_slice(),
        slice<unsigned>::from_raw_parts(values.as_slice().as_raw_ptr(), symbols.len()));
    if (result.is_err()) return Err(Error::InvalidData());
    auto table = result.unwrap();
    // The all-ones code is reserved so fill bits cannot decode to a symbol.
    if (table.complete()) return Err(Error::InvalidData());
    return Ok(rstd::move(table));
}
} // namespace lijpeg
