# External validation (frozen ensemble, threshold 0.5040)

| set | n (mel) | sensitivity | specificity | AUC | accuracy* | ECE | Brier |
|---|---|---|---|---|---|---|---|
| external | 5503 (559) | 0.106 (0.081-0.133) | 0.989 (0.986-0.992) | 0.716 (0.688-0.743) | 0.899 (0.889-0.909) | 0.067 | 0.088 |
| external_posthoc_all_sampled_exact_dedupe_only | 6000 (584) | 0.104 (0.081-0.131) | 0.990 (0.987-0.993) | 0.711 (0.685-0.737) | 0.904 (0.895-0.913) | 0.064 | 0.084 |
| ham_test | 1503 (168) | 0.708 (0.609-0.796) | 0.933 (0.917-0.949) | 0.926 (0.901-0.948) | 0.908 (0.890-0.926) | 0.060 | 0.070 |
| ham_oof_secondary | 8512 (945) | 0.695 (0.657-0.731) | 0.920 (0.912-0.927) | 0.916 (0.903-0.926) | 0.895 (0.887-0.903) | 0.071 | 0.077 |

*accuracy depends on prevalence; the external set is melanoma-enriched by design.
External PPV at natural ISIC 2020 prevalence (0.0176): 0.148 (0.107-0.202)

## Subgroups: external
| group | n | n mel | sens | spec | AUC | CI (sens / spec / AUC) |
|---|---|---|---|---|---|---|
| age_band=40-59 | 2586 | 188 | 0.06 | 0.99 | 0.69 | 0.03-0.10 / 0.99-1.00 / 0.64-0.73 |
| age_band=<40 | 1205 | 66 | 0.06 | 1.00 | 0.69 | 0.01-0.13 / 1.00-1.00 / 0.60-0.78 |
| age_band=>=60 | 1697 | 305 | 0.14 | 0.97 | 0.71 | 0.10-0.18 / 0.96-0.98 / 0.67-0.74 |
| age_band=unknown | 15 | 0 | nan | nan | nan | n too small |
| sex_g=female | 2630 | 212 | 0.06 | 0.99 | 0.68 | 0.03-0.10 / 0.99-1.00 / 0.64-0.73 |
| sex_g=male | 2859 | 347 | 0.13 | 0.99 | 0.74 | 0.10-0.17 / 0.98-0.99 / 0.71-0.78 |
| sex_g=unknown | 14 | 0 | nan | nan | nan | n too small |
| site_g=head_neck | 367 | 74 | 0.12 | 0.97 | 0.71 | 0.05-0.20 / 0.95-0.99 / 0.64-0.78 |
| site_g=lower_limb | 1380 | 115 | 0.10 | 0.99 | 0.67 | 0.05-0.15 / 0.99-1.00 / 0.62-0.73 |
| site_g=trunk | 2319 | 220 | 0.14 | 0.99 | 0.72 | 0.09-0.19 / 0.98-0.99 / 0.67-0.76 |
| site_g=unknown | 574 | 46 | 0.02 | 1.00 | 0.74 | 0.00-0.07 / 0.99-1.00 / 0.66-0.82 |
| site_g=upper_limb | 863 | 104 | 0.07 | 0.99 | 0.71 | 0.02-0.12 / 0.98-1.00 / 0.65-0.77 |

## Subgroups: ham_test
| group | n | n mel | sens | spec | AUC | CI (sens / spec / AUC) |
|---|---|---|---|---|---|---|
| age_band=40-59 | 640 | 40 | 0.68 | 0.96 | 0.93 | 0.47-0.85 / 0.94-0.98 / 0.89-0.97 |
| age_band=<40 | 298 | 19 | 0.32 | 0.96 | 0.84 | n too small |
| age_band=>=60 | 555 | 109 | 0.79 | 0.88 | 0.92 | 0.68-0.88 / 0.84-0.91 / 0.89-0.95 |
| age_band=unknown | 10 | 0 | nan | nan | nan | n too small |
| sex_g=female | 715 | 75 | 0.67 | 0.95 | 0.92 | 0.51-0.81 / 0.92-0.97 / 0.88-0.95 |
| sex_g=male | 780 | 93 | 0.74 | 0.92 | 0.93 | 0.62-0.85 / 0.90-0.95 / 0.90-0.96 |
| sex_g=unknown | 8 | 0 | nan | nan | nan | n too small |
| site_g=acral_genital_other | 8 | 0 | nan | nan | nan | n too small |
| site_g=head_neck | 168 | 27 | 0.74 | 0.88 | 0.86 | n too small |
| site_g=lower_limb | 342 | 40 | 0.55 | 0.93 | 0.91 | 0.33-0.75 / 0.89-0.96 / 0.86-0.95 |
| site_g=trunk | 776 | 76 | 0.83 | 0.95 | 0.97 | 0.73-0.91 / 0.93-0.97 / 0.94-0.98 |
| site_g=unknown | 33 | 0 | nan | nan | nan | n too small |
| site_g=upper_limb | 176 | 25 | 0.56 | 0.90 | 0.86 | n too small |

## Subgroups: ham_oof_secondary
| group | n | n mel | sens | spec | AUC | CI (sens / spec / AUC) |
|---|---|---|---|---|---|---|
| age_band=40-59 | 3840 | 321 | 0.67 | 0.94 | 0.94 | 0.60-0.73 / 0.93-0.95 / 0.92-0.95 |
| age_band=<40 | 1578 | 74 | 0.45 | 0.95 | 0.85 | 0.30-0.60 / 0.93-0.96 / 0.78-0.90 |
| age_band=>=60 | 3047 | 548 | 0.74 | 0.87 | 0.89 | 0.69-0.79 / 0.86-0.89 / 0.87-0.91 |
| age_band=unknown | 47 | 2 | 1.00 | 0.89 | 0.99 | n too small |
| sex_g=female | 3837 | 349 | 0.62 | 0.94 | 0.90 | 0.55-0.68 / 0.93-0.95 / 0.88-0.92 |
| sex_g=male | 4626 | 596 | 0.74 | 0.91 | 0.92 | 0.69-0.79 / 0.90-0.92 / 0.91-0.94 |
| sex_g=unknown | 49 | 0 | nan | nan | nan | n too small |
| site_g=acral_genital_other | 47 | 0 | nan | nan | nan | n too small |
| site_g=head_neck | 929 | 137 | 0.74 | 0.87 | 0.89 | 0.66-0.83 / 0.84-0.89 / 0.86-0.93 |
| site_g=lower_limb | 2054 | 180 | 0.60 | 0.95 | 0.91 | 0.51-0.69 / 0.94-0.96 / 0.89-0.94 |
| site_g=trunk | 4249 | 429 | 0.69 | 0.93 | 0.92 | 0.64-0.75 / 0.91-0.94 / 0.91-0.94 |
| site_g=unknown | 201 | 10 | 0.50 | 0.90 | 0.79 | n too small |
| site_g=upper_limb | 1032 | 189 | 0.76 | 0.88 | 0.91 | 0.68-0.84 / 0.86-0.91 / 0.88-0.94 |
