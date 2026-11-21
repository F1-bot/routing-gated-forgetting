# MI300X exploratory extension: summary (EXPLORATORY, outside the registered study)

## Stage 2: held-out cross-entropy (fp32, 4,096-token windows)

| step | tokens (B) | MoE val09 | NESTOR val09 | gap val09 | MoE val10 | NESTOR val10 | gap val10 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1908 | 0.5002 | 4.7300 | 4.8304 | 0.1004 | 4.7682 | 4.8688 | 0.1006 |
| 3816 | 1.0003 | 4.1153 | 4.1039 | -0.0114 | 4.1542 | 4.1415 | -0.0126 |
| 7632 | 2.0007 | 3.8091 | 3.7692 | -0.0399 | 3.8572 | 3.8198 | -0.0374 |
| 11448 | 3.001 | 3.6563 | 3.6125 | -0.0437 | 3.7150 | 3.6722 | -0.0428 |
| 19080 | 5.0017 | 3.3876 | 3.3581 | -0.0296 | 3.4624 | 3.4335 | -0.0289 |

## Stage 1: context extension (first S tokens of 200 held-out documents, chunked-head fp32)

| model | S | setting | steps | CE | minus MoE (MI300X) | MoE local |
|---|---:|---|---:|---:|---:|---:|
| moe_100m | 8192 | equal_tokens | 48 | 4.6348 | 0.0000 | 4.6348 |
| nestor_100m | 8192 | equal_tokens | 48 | 4.8075 | 0.1728 | 4.6348 |
| nestor_100m | 8192 | equal_flops_new | 52 | 4.8050 | 0.1703 | 4.6348 |
| moe_100m | 16384 | equal_tokens | 48 | 4.6259 | 0.0000 | 4.6260 |
| nestor_100m | 16384 | equal_tokens | 48 | 4.8125 | 0.1865 | 4.6260 |
| nestor_100m | 16384 | equal_flops_new | 54 | 4.8084 | 0.1824 | 4.6260 |
