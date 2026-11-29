# MatCompressor benchmark: 16K resin printer layer

Compares every compressor in `MatCompressor.AvailableCompressors` on one layer image from a sliced resin 3D print: a mostly black, binary 8-bit mask.

## Setup

| | |
|---|---|
| Date | 2026-11-29 |
| Library | EmguExtensions v0.4.2 (Release, `net11.0`), Emgu.CV 5.1.0.6721 (`runtime.mini.windows`) |
| Runtime | .NET SDK 11.0.100 |
| CPU | Intel Core i9-13900K, Windows 11 |
| Print | 973 layers, 0.1 mm layer height, 16K printer resolution |
| Layer | Middle layer (`layer486.png`, number 487 of 973), read with `ImreadModes.Unchanged` |
| Format | 15120×6230, `Cv8U`, 1 channel: 89.83 MiB raw |
| Content | 4.96% non-zero pixels; the slicer's own PNG file is 278 KiB |

Method:

- Each compressor runs at `Fastest`, `Optimal` and `SmallestSize`; `None` runs only once.
- Each one starts with a warm-up run, whose output is decompressed and compared with the source. Every result was byte-exact.
- Each time is the median of 3 to 11 single-threaded runs: once 3 runs are done, it stops after 2 s.
- Decompression writes into a preallocated `Mat`.
- Sizes are in KiB; ratio = raw size / compressed size; times are in ms.

> I also tried a benchmark of all 973 layers, with 32 layers compressed in parallel per chunk. It used up the memory of a 64 GB machine. That was most likely `SmallestSize`: Brotli and Zstandard use large working buffers at their highest levels, and 32 of them were working on 90 MiB inputs at once. So these results cover one representative layer.

## Results

| Compressor | Level | Size KiB | Ratio | Compress ms | Decompress ms |
|---|---|---:|---:|---:|---:|
| None | — | 91990 | 1× | 12.0 | 4.2 |
| PNG | Fastest | 639 | 144× | 328.0 | 73.3 |
| PNG | Optimal | 633 | 145× | 330.7 | 73.0 |
| PNG | SmallestSize | 284 | 323× | 775.8 | 80.5 |
| TIFF | Fastest | 880 | 104× | 104.0 | 160.1 |
| TIFF | Optimal | 874 | 105× | 103.3 | 161.2 |
| TIFF | SmallestSize | 537 | 171× | 554.5 | 166.2 |
| Deflate | Fastest | 1059 | 87× | 15.2 | 5.6 |
| Deflate | Optimal | 257 | 358× | 32.2 | 5.4 |
| Deflate | SmallestSize | 246 | 374× | 561.3 | 5.0 |
| GZip | Fastest | 1059 | 87× | 16.2 | 8.0 |
| GZip | Optimal | 257 | 358× | 33.6 | 8.2 |
| GZip | SmallestSize | 246 | 374× | 563.2 | 8.7 |
| ZLib | Fastest | 1059 | 87× | 15.8 | 7.0 |
| ZLib | Optimal | 257 | 358× | 33.1 | 7.5 |
| ZLib | SmallestSize | 246 | 374× | 560.7 | 8.0 |
| Brotli | Fastest | 266 | 346× | 10.7 | 50.2 |
| Brotli | Optimal | 187 | 492× | 56.5 | 37.6 |
| Brotli | SmallestSize | **165** | **558×** | 6525.2 | 45.0 |
| Zstandard | Fastest | 213 | 431× | 11.8 | 8.6 |
| Zstandard | Optimal | 215 | 428× | 16.5 | 9.4 |
| Zstandard | SmallestSize | 167 | 550× | 8875.0 | 20.5 |
| Deflate+Delta | Fastest | 1075 | 86× | 31.5 | 13.8 |
| Deflate+Delta | Optimal | 290 | 318× | 48.9 | 13.5 |
| Deflate+Delta | SmallestSize | 276 | 334× | 608.3 | 13.3 |
| Brotli+Delta | Fastest | 276 | 333× | 27.8 | 56.7 |
| Brotli+Delta | Optimal | 203 | 452× | 72.8 | 46.1 |
| Brotli+Delta | SmallestSize | 184 | 501× | 6929.4 | 48.1 |
| Zstandard+Delta | Fastest | 209 | 439× | 28.0 | 15.8 |
| Zstandard+Delta | Optimal | 215 | 428× | 32.7 | 16.1 |
| Zstandard+Delta | SmallestSize | 178 | 516× | 9417.2 | 28.6 |

## Findings

- **Zstandard `Fastest` is the best choice for layers.**
  - It produces 213 KiB, smaller than the slicer's own PNG, in 12 ms to compress and 9 ms to decompress.
  - `PNG` `Optimal` is about 3× bigger, takes 28× longer to compress and 8× longer to decompress.
- **The delta filter does not help binary masks.**
  - With Deflate and Brotli, the delta versions are larger: by 1–13% with Deflate and 4–12% with Brotli.
  - With Zstandard the delta version is about the same size: 2% smaller at `Fastest`, the same at `Optimal`, 7% larger at `SmallestSize`.
  - Every delta version is slower.
  - Use plain stream compressors here; keep the delta variants for continuous-tone data (see [MatCompressor-Photo.md](MatCompressor-Photo.md)).
- **Brotli `Optimal` is the size-focused alternative.** It is 12% smaller than Zstandard (187 KiB), but compresses in 57 ms and decompresses in 38 ms, about 4× slower to decompress.
- **`SmallestSize` is not worth it for Brotli and Zstandard.** It saves only about 20% over Zstandard `Fastest`, takes 6.5–9.4 s per layer, and needs a lot of memory when layers are compressed in parallel.
- **PNG and TIFF are the slowest.** TIFF also produces the largest files apart from the `Fastest` level of the Deflate family (Deflate, GZip, ZLib, Deflate+Delta). With OpenCV's encoder settings, our `PNG` output is more than twice the size of the slicer's own PNG file.
- **GZip and ZLib** produce the same sizes as Deflate, with 2–3 ms more decompression time.
