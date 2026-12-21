# Mitten code check matrices

The files `<n>_<k>_<d>/Hx.npy` and `<n>_<k>_<d>/Hz.npy` are the X- and Z-type
parity-check matrices of three mitten codes,

| Directory | Code |
|---|---|
| `150_30_10` | [[150, 30, 10]] |
| `300_60_14` | [[300, 60, 14]] |
| `540_108_18` | [[540, 108, 18]] |

introduced in A. Bhardwaj *et al.*, "High-rate qLDPC processors",
arXiv:2607.28795.

They are unmodified copies of
`processor_codes/mitten/[[n,k,d]]/{Hx,Hz}.npy` from
<https://github.com/a7b/yarn> at commit
`1b58edd24e19b6b5da6814fd3a74ebb376b6e90f`, distributed under the MIT licence
reproduced in [`LICENSE`](LICENSE) in this directory.

MD5 checksums (verified by `triage.codes.MittenCode` on load):

| File | MD5 |
|---|---|
| `150_30_10/Hx.npy` | `be5ddff614767cf1755edfbc2e23fa9b` |
| `150_30_10/Hz.npy` | `ecf04b9bd8e17c1f0de836cc5d520fa2` |
| `300_60_14/Hx.npy` | `c01e962284130b570f09b694e63d1063` |
| `300_60_14/Hz.npy` | `3498b0c0d4c2cd8bea38f76b0c8f10f1` |
| `540_108_18/Hx.npy` | `68fdc66518b5da0adb54158f9ceaf45a` |
| `540_108_18/Hz.npy` | `94bb8db1ffbfd6a368c60699ca37ca8f` |
