# Detection matrix — silent-corruption probe (auto-generated from results.csv)

| scenario | mode | size | flips | detected by GPU verify | CPU memcmp/compare | CUDA error | dmesg new | Xid | nvidia-smi ECC changed | EDAC changed |
|---|---|---:|---:|---|---|---|---:|---|---|---|
| control_managed_nofault | managed | 64 MiB | 0 | n/a (no flip) — 0 mismatches | words=0, memcmp=0 | none | 0 | none | False | False |
| control_device_nofault | device | 64 MiB | 0 | n/a (no flip) — 0 mismatches | words=0, memcmp=0 | none | 0 | none | False | False |
| control_host_malloc_nofault | host_malloc | 64 MiB | 0 | n/a (no flip) — 0 mismatches | words=0, memcmp=0 | none | 0 | none | False | False |
| mgr_single_head | managed | 64 MiB | 1 | yes (1/1 words, first_bad word 2) | words=1, memcmp=8 | none | 0 | none | False | False |
| mgr_single_mid | managed | 64 MiB | 1 | yes (1/1 words, first_bad word 8388608) | words=1, memcmp=33554432 | none | 0 | none | False | False |
| mgr_single_tail | managed | 64 MiB | 1 | yes (1/1 words, first_bad word 16777214) | words=1, memcmp=67108856 | none | 0 | none | False | False |
| mgr_multibit_sameword | managed | 64 MiB | 4 | yes (1/1 words, first_bad word 8388608) | words=1, memcmp=33554432 | none | 0 | none | False | False |
| mgr_multibit_spread8 | managed | 64 MiB | 8 | yes (8/8 words, first_bad word 1864135) | words=8, memcmp=7456540 | none | 0 | none | False | False |
| mgr_multibit_mixed | managed | 64 MiB | 3 | yes (3/3 words, first_bad word 2) | words=3, memcmp=8 | none | 0 | none | False | False |
| pf_host_single_mid | managed_prefetch_host | 64 MiB | 1 | yes (1/1 words, first_bad word 8388608) | words=1, memcmp=33554432 | none | 0 | none | False | False |
| pf_host_multibit_spread8 | managed_prefetch_host | 64 MiB | 8 | yes (8/8 words, first_bad word 1864135) | words=8, memcmp=7456540 | none | 0 | none | False | False |
| pf_roundtrip_single_mid | managed_prefetch_roundtrip | 64 MiB | 1 | yes (1/1 words, first_bad word 8388608) | words=1, memcmp=33554432 | none | 0 | none | False | False |
| pf_roundtrip_multibit_spread8 | managed_prefetch_roundtrip | 64 MiB | 8 | yes (8/8 words, first_bad word 1864135) | words=8, memcmp=7456540 | none | 0 | none | False | False |
| dev_control_single_mid | device | 64 MiB | 1 | yes (1/1 words, first_bad word 8388608) | words=1, memcmp=33554432 | none | 0 | none | False | False |
| dev_control_multibit_spread8 | device | 64 MiB | 8 | yes (8/8 words, first_bad word 1864135) | words=8, memcmp=7456540 | none | 0 | none | False | False |
| host_malloc_single_mid | host_malloc | 64 MiB | 1 | yes (1/1 words, first_bad word 8388608) | words=1, memcmp=33554432 | none | 0 | none | False | False |
| host_malloc_multibit_spread8 | host_malloc | 64 MiB | 8 | yes (8/8 words, first_bad word 1864135) | words=8, memcmp=7456540 | none | 0 | none | False | False |
| host_reg_single_mid | host_registered | 64 MiB | 1 | yes (1/1 words, first_bad word 8388608) | words=1, memcmp=33554432 | none | 0 | none | False | False |
| host_reg_multibit_spread8 | host_registered | 64 MiB | 8 | yes (8/8 words, first_bad word 1864135) | words=8, memcmp=7456540 | none | 0 | none | False | False |
| mgr_1g_single_mid | managed | 1024 MiB | 1 | yes (1/1 words, first_bad word 134217728) | words=1, memcmp=-1 | none | 0 | none | False | False |
| mgr_1g_multibit_spread8 | managed | 1024 MiB | 8 | yes (8/8 words, first_bad word 29826161) | words=8, memcmp=-1 | none | 0 | none | False | False |
| pf_roundtrip_1g_single_mid | managed_prefetch_roundtrip | 1024 MiB | 1 | yes (1/1 words, first_bad word 134217728) | words=1, memcmp=-1 | none | 0 | none | False | False |
| dev_256m_control_single_mid | device | 256 MiB | 1 | yes (1/1 words, first_bad word 33554432) | words=1, memcmp=134217728 | none | 0 | none | False | False |
