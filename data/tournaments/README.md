# Tournament configuration data

`worldcup_2026_groups.csv` is the canonical 2026 team/group/rank input used by the production transition simulator. Keep team names aligned with `data/name_aliases.csv` and the model artifacts.

For strict production runs with the 2026 third-place bracket allocation, provide a CSV with the official FIFA 495-row lookup table and pass it with `--third-place-allocation` plus `--strict-third-place-allocation`.

Required columns:

```text
qualified_third_groups,match_74,match_77,match_79,match_80,match_81,match_82,match_85,match_87
```

`qualified_third_groups` should contain the eight qualifying third-place group letters, for example `ABCDEFGI`. Each `match_*` column contains the group letter assigned to that Round-of-32 third-place slot.
