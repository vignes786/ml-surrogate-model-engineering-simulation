# Data

The real dataset (`igsm_sweep_matrix_lp_hp_fixed.csv`, 10,000 designs) was generated with the IGSM geometry model of Lacevic (2025) and is not public.

To run the pipeline, create a synthetic dataset with the same layout:

```bash
python scripts/make_synthetic_data.py --n 1000
```

Row layout (6,409 columns): 9 scalar inputs, then 1,600 LP rotor angles, 1,600 LP port areas, 1,600 HP rotor angles and 1,600 HP port areas. Input columns 7 to 9 are the LP window start and end angles and the maximum working chamber area.
