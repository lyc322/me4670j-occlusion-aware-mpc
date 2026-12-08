# D1 component ablation

Each row turns one more component on top of C, on the same instances.

## blind_wall1_fast

| variant | what is added | docked | collisions | mean time [s] | median clearance [m] |
|---|---|---|---|---|---|
| C | C baseline | 2/6 | 4 | 21.9 | -0.01 |
| +stop | a true stop | 2/6 | 4 | 21.9 | -0.02 |
| +dir | + directional block | 4/6 | 2 | 22.6 | 0.35 |
| +esc | + escape commit | 4/6 | 2 | 22.6 | 0.35 |
| +yield | + lateral yield (off in D) | 0/6 | 6 | nan | -0.04 |

## corner_fast

| variant | what is added | docked | collisions | mean time [s] | median clearance [m] |
|---|---|---|---|---|---|
| C | C baseline | 6/6 | 0 | 31.4 | 0.76 |
| +stop | a true stop | 6/6 | 0 | 31.2 | 0.75 |
| +dir | + directional block | 6/6 | 0 | 31.2 | 0.75 |
| +esc | + escape commit | 6/6 | 0 | 31.2 | 0.75 |
| +yield | + lateral yield (off in D) | 1/6 | 3 | 43.6 | -0.01 |
