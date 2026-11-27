# Integrity report

- valid runs: 10062; failed runs: 1
- runs with empty optimizer: 0
- runs whose backbone did not change: 0
- SSL runs starting from default BN stats: 0
- pre-trainings whose loss fell by less than 10%: 1 of 186
  Wine/FCN/contrastive
- first errors: NATOPS->NATOPS ValueError('Could not download files for NATOPS from Zenodo record 11206248: Val

# Macro-F1 (mean over runs)
```
                                                mean     std  count
setting   ssl_method  bn_strategy label_spec                       
in-domain contrastive AdaBN       10shot      0.7522  0.1925    186
                                  5shot       0.6986  0.2025    186
                                  full        0.8307  0.1512    186
                      BN-F        10shot      0.7535  0.1934    186
                                  5shot       0.7000  0.2011    186
                                  full        0.8345  0.1470    186
                      BN-LR       10shot      0.7683  0.1945    186
                                  5shot       0.7114  0.2068    186
                                  full        0.8397  0.1565    186
                      BN-P        10shot      0.7531  0.1935    186
                                  5shot       0.7025  0.1987    186
                                  full        0.8310  0.1496    186
                      BN-U        10shot      0.7699  0.1941    186
                                  5shot       0.7128  0.2070    186
                                  full        0.8389  0.1569    186
                      IN-Adapt    10shot      0.7704  0.1897    186
                                  5shot       0.7173  0.2041    186
                                  full        0.8336  0.1637    186
          none        BN-U        10shot      0.7678  0.1929    186
                                  5shot       0.7121  0.2074    186
                                  full        0.8410  0.1566    186
          tnc         AdaBN       10shot      0.7509  0.1910    186
                                  5shot       0.6954  0.2051    186
                                  full        0.8226  0.1535    186
                      BN-F        10shot      0.7506  0.1898    186
                                  5shot       0.6952  0.2030    186
                                  full        0.8249  0.1509    186
                      BN-LR       10shot      0.7673  0.1930    186
                                  5shot       0.7095  0.2072    186
                                  full        0.8418  0.1512    186
                      BN-P        10shot      0.7496  0.1909    186
                                  5shot       0.6947  0.2022    186
                                  full        0.8240  0.1504    186
                      BN-U        10shot      0.7673  0.1929    186
                                  5shot       0.7090  0.2077    186
                                  full        0.8422  0.1514    186
                      IN-Adapt    10shot      0.7599  0.1877    186
                                  5shot       0.7030  0.2022    186
                                  full        0.8308  0.1596    186
transfer  contrastive AdaBN       10shot      0.7645  0.1391     72
                                  5shot       0.7329  0.1485     72
                                  full        0.8546  0.0831     72
                      BN-F        10shot      0.7621  0.1396     72
                                  5shot       0.7203  0.1457     72
                                  full        0.8523  0.0802     72
                      BN-LR       10shot      0.7733  0.1388     72
                                  5shot       0.7432  0.1455     72
                                  full        0.8601  0.0900     72
                      BN-P        10shot      0.7587  0.1379     72
                                  5shot       0.7175  0.1451     72
                                  full        0.8514  0.0810     72
                      BN-U        10shot      0.7726  0.1376     72
                                  5shot       0.7459  0.1462     72
                                  full        0.8590  0.0901     72
                      IN-Adapt    10shot      0.7809  0.1323     72
                                  5shot       0.7572  0.1375     72
                                  full        0.8617  0.0830     72
          none        BN-U        10shot      0.7647  0.1417     72
                                  5shot       0.7340  0.1479     72
                                  full        0.8649  0.0869     72
          tnc         AdaBN       10shot      0.7481  0.1479     72
                                  5shot       0.7275  0.1502     72
                                  full        0.8420  0.0922     72
                      BN-F        10shot      0.7424  0.1520     72
                                  5shot       0.7246  0.1542     72
                                  full        0.8436  0.0973     72
                      BN-LR       10shot      0.7622  0.1441     72
                                  5shot       0.7391  0.1541     72
                                  full        0.8566  0.0936     72
                      BN-P        10shot      0.7434  0.1513     72
                                  5shot       0.7273  0.1533     72
                                  full        0.8448  0.0954     72
                      BN-U        10shot      0.7634  0.1419     72
                                  5shot       0.7413  0.1533     72
                                  full        0.8550  0.0930     72
                      IN-Adapt    10shot      0.7695  0.1305     72
                                  5shot       0.7363  0.1388     72
                                  full        0.8520  0.0867     72
```

# SSL gain over supervised-from-scratch (per-block mean; blocks with gain > 0)
```
                                              mean_gain  blocks_positive  blocks
setting   ssl_method  bn_strategy label_spec                                    
in-domain contrastive AdaBN       10shot        -0.0156                9      31
                                  5shot         -0.0135               10      31
                                  full          -0.0103               10      31
                      BN-F        10shot        -0.0143                9      31
                                  5shot         -0.0121               11      31
                                  full          -0.0065                7      31
                      BN-LR       10shot         0.0005               12      31
                                  5shot         -0.0008               17      31
                                  full          -0.0013               15      31
                      BN-P        10shot        -0.0147                9      31
                                  5shot         -0.0096               12      31
                                  full          -0.0099                8      31
                      BN-U        10shot         0.0022               13      31
                                  5shot          0.0006               17      31
                                  full          -0.0020               11      31
                      IN-Adapt    10shot         0.0026               16      31
                                  5shot          0.0052               18      31
                                  full          -0.0074               13      31
          tnc         AdaBN       10shot        -0.0169                8      31
                                  5shot         -0.0167                8      31
                                  full          -0.0184                7      31
                      BN-F        10shot        -0.0172                9      31
                                  5shot         -0.0170                9      31
                                  full          -0.0161                8      31
                      BN-LR       10shot        -0.0005               13      31
                                  5shot         -0.0027               13      31
                                  full           0.0008               10      31
                      BN-P        10shot        -0.0182               11      31
                                  5shot         -0.0174                7      31
                                  full          -0.0170                9      31
                      BN-U        10shot        -0.0005               12      31
                                  5shot         -0.0031               13      31
                                  full           0.0012               12      31
                      IN-Adapt    10shot        -0.0079               10      31
                                  5shot         -0.0092               17      31
                                  full          -0.0102               11      31
transfer  contrastive AdaBN       10shot        -0.0002                3       8
                                  5shot         -0.0012                4       8
                                  full          -0.0103                3       8
                      BN-F        10shot        -0.0026                4       8
                                  5shot         -0.0138                2       8
                                  full          -0.0126                2       8
                      BN-LR       10shot         0.0086                6       8
                                  5shot          0.0092                4       8
                                  full          -0.0048                3       8
                      BN-P        10shot        -0.0059                4       8
                                  5shot         -0.0165                2       8
                                  full          -0.0135                2       8
                      BN-U        10shot         0.0079                5       8
                                  5shot          0.0119                6       8
                                  full          -0.0059                3       8
                      IN-Adapt    10shot         0.0162                6       8
                                  5shot          0.0232                5       8
                                  full          -0.0032                4       8
          tnc         AdaBN       10shot        -0.0165                2       8
                                  5shot         -0.0065                4       8
                                  full          -0.0229                0       8
                      BN-F        10shot        -0.0223                0       8
                                  5shot         -0.0095                3       8
                                  full          -0.0213                0       8
                      BN-LR       10shot        -0.0024                3       8
                                  5shot          0.0051                5       8
                                  full          -0.0083                3       8
                      BN-P        10shot        -0.0212                0       8
                                  5shot         -0.0067                3       8
                                  full          -0.0201                0       8
                      BN-U        10shot        -0.0013                4       8
                                  5shot          0.0072                5       8
                                  full          -0.0099                3       8
                      IN-Adapt    10shot         0.0048                4       8
                                  5shot          0.0022                4       8
                                  full          -0.0129                3       8
```

# Diagnostics
```
                                     n_steps  enc_rel_change  bn_mean_drift_rms  bn_var_drift_rms  cka_start_end
setting   ssl_method  bn_strategy                                                                               
in-domain contrastive AdaBN        1032.0860          0.4367             0.0000            0.0000         0.6665
                      BN-F         1032.0860          0.4657             0.0000            0.0000         0.6621
                      BN-LR        1032.0860          0.4492             0.7378            5.8504         0.7096
                      BN-P         1032.0860          0.4653             0.0000            0.0000         0.6433
                      BN-U         1032.0860          0.4476             0.7559            5.9335         0.7094
                      IN-Adapt     1032.0860          0.4434                NaN               NaN         0.5868
          none        BN-U         1032.0860          0.4079             0.4715            3.1067         0.5744
          tnc         AdaBN        1032.0860          0.5182             0.0000            0.0000         0.7334
                      BN-F         1032.0860          0.5377             0.0000            0.0000         0.7040
                      BN-LR        1032.0860          0.5357             1.3160           24.8324         0.6914
                      BN-P         1032.0860          0.5392             0.0000            0.0000         0.6878
                      BN-U         1032.0860          0.5332             1.3329           25.1220         0.6928
                      IN-Adapt     1032.0860          0.5602                NaN               NaN         0.4793
transfer  contrastive AdaBN        1011.6667          0.4769             0.0000            0.0000         0.6504
                      BN-F         1011.6667          0.5099             0.0000            0.0000         0.6544
                      BN-LR        1011.6667          0.4782             0.6376            3.1267         0.7165
                      BN-P         1011.6667          0.5136             0.0000            0.0000         0.6339
                      BN-U         1011.6667          0.4787             0.6578            3.2037         0.7105
                      IN-Adapt     1011.6667          0.4513                NaN               NaN         0.5731
          none        BN-U         1011.6667          0.4387             0.3901            1.3200         0.4767
          tnc         AdaBN        1011.6667          0.5191             0.0000            0.0000         0.7168
                      BN-F         1011.6667          0.5523             0.0000            0.0000         0.7213
                      BN-LR        1011.6667          0.5682             1.2225           13.4545         0.7340
                      BN-P         1011.6667          0.5524             0.0000            0.0000         0.7049
                      BN-U         1011.6667          0.5669             1.2424           13.6305         0.7392
                      IN-Adapt     1011.6667          0.5880                NaN               NaN         0.4740
```

# Statistical tests over blocks

### in-domain / contrastive / all labels: 31 blocks x 6 strategies
Friedman chi2=12.086, p=0.0336; Nemenyi CD(0.05)=1.354
Mean rank / mean macro-F1:
  IN-Adapt  2.89 / 0.7738
  BN-U      3.15 / 0.7739
  BN-LR     3.19 / 0.7731
  BN-F      3.56 / 0.7627
  BN-P      4.00 / 0.7622
  AdaBN     4.21 / 0.7605
Pairwise Wilcoxon signed-rank over blocks (Holm):
  BN-U vs BN-LR: diff=+0.0008 p_holm=1
  BN-U vs BN-F: diff=+0.0112 p_holm=0.478
  BN-U vs BN-P: diff=+0.0117 p_holm=0.478
  BN-U vs AdaBN: diff=+0.0134 p_holm=0.0816
  BN-U vs IN-Adapt: diff=+0.0001 p_holm=1
  BN-LR vs BN-F: diff=+0.0104 p_holm=0.472
  BN-LR vs BN-P: diff=+0.0109 p_holm=0.478
  BN-LR vs AdaBN: diff=+0.0126 p_holm=0.106
  BN-LR vs IN-Adapt: diff=-0.0007 p_holm=1
  BN-F vs BN-P: diff=+0.0005 p_holm=0.763
  BN-F vs AdaBN: diff=+0.0022 p_holm=0.478
  BN-F vs IN-Adapt: diff=-0.0111 p_holm=0.532
  BN-P vs AdaBN: diff=+0.0017 p_holm=0.64
  BN-P vs IN-Adapt: diff=-0.0116 p_holm=0.64
  AdaBN vs IN-Adapt: diff=-0.0133 p_holm=0.44

### in-domain / contrastive / 5shot: 31 blocks x 6 strategies
Friedman chi2=8.815, p=0.117; Nemenyi CD(0.05)=1.354
Mean rank / mean macro-F1:
  IN-Adapt  2.98 / 0.7173
  BN-U      3.13 / 0.7128
  BN-LR     3.27 / 0.7114
  BN-P      3.60 / 0.7025
  BN-F      3.95 / 0.7000
  AdaBN     4.06 / 0.6986
Pairwise Wilcoxon signed-rank over blocks (Holm):
  BN-U vs BN-LR: diff=+0.0014 p_holm=1
  BN-U vs BN-F: diff=+0.0128 p_holm=0.685
  BN-U vs BN-P: diff=+0.0103 p_holm=1
  BN-U vs AdaBN: diff=+0.0141 p_holm=0.695
  BN-U vs IN-Adapt: diff=-0.0046 p_holm=1
  BN-LR vs BN-F: diff=+0.0114 p_holm=1
  BN-LR vs BN-P: diff=+0.0089 p_holm=1
  BN-LR vs AdaBN: diff=+0.0127 p_holm=1
  BN-LR vs IN-Adapt: diff=-0.0059 p_holm=1
  BN-F vs BN-P: diff=-0.0025 p_holm=1
  BN-F vs AdaBN: diff=+0.0013 p_holm=1
  BN-F vs IN-Adapt: diff=-0.0173 p_holm=0.309
  BN-P vs AdaBN: diff=+0.0038 p_holm=1
  BN-P vs IN-Adapt: diff=-0.0148 p_holm=1
  AdaBN vs IN-Adapt: diff=-0.0187 p_holm=0.265

### in-domain / contrastive / 10shot: 31 blocks x 6 strategies
Friedman chi2=17.144, p=0.00423; Nemenyi CD(0.05)=1.354
Mean rank / mean macro-F1:
  BN-U      2.71 / 0.7699
  IN-Adapt  3.05 / 0.7704
  BN-LR     3.16 / 0.7683
  BN-F      3.94 / 0.7535
  BN-P      3.95 / 0.7531
  AdaBN     4.19 / 0.7522
Pairwise Wilcoxon signed-rank over blocks (Holm):
  BN-U vs BN-LR: diff=+0.0017 p_holm=0.572
  BN-U vs BN-F: diff=+0.0164 p_holm=0.203
  BN-U vs BN-P: diff=+0.0169 p_holm=0.185
  BN-U vs AdaBN: diff=+0.0178 p_holm=0.166
  BN-U vs IN-Adapt: diff=-0.0005 p_holm=1
  BN-LR vs BN-F: diff=+0.0148 p_holm=0.33
  BN-LR vs BN-P: diff=+0.0152 p_holm=0.333
  BN-LR vs AdaBN: diff=+0.0161 p_holm=0.185
  BN-LR vs IN-Adapt: diff=-0.0021 p_holm=1
  BN-F vs BN-P: diff=+0.0004 p_holm=1
  BN-F vs AdaBN: diff=+0.0013 p_holm=1
  BN-F vs IN-Adapt: diff=-0.0169 p_holm=0.572
  BN-P vs AdaBN: diff=+0.0009 p_holm=1
  BN-P vs IN-Adapt: diff=-0.0174 p_holm=0.568
  AdaBN vs IN-Adapt: diff=-0.0182 p_holm=0.369

### in-domain / contrastive / full: 31 blocks x 6 strategies
Friedman chi2=10.641, p=0.059; Nemenyi CD(0.05)=1.354
Mean rank / mean macro-F1:
  BN-LR     3.00 / 0.8397
  IN-Adapt  3.11 / 0.8336
  BN-U      3.13 / 0.8389
  BN-F      3.74 / 0.8345
  BN-P      3.94 / 0.8310
  AdaBN     4.08 / 0.8307
Pairwise Wilcoxon signed-rank over blocks (Holm):
  BN-U vs BN-LR: diff=-0.0008 p_holm=1
  BN-U vs BN-F: diff=+0.0044 p_holm=1
  BN-U vs BN-P: diff=+0.0079 p_holm=1
  BN-U vs AdaBN: diff=+0.0083 p_holm=1
  BN-U vs IN-Adapt: diff=+0.0053 p_holm=1
  BN-LR vs BN-F: diff=+0.0052 p_holm=1
  BN-LR vs BN-P: diff=+0.0087 p_holm=0.742
  BN-LR vs AdaBN: diff=+0.0090 p_holm=0.962
  BN-LR vs IN-Adapt: diff=+0.0061 p_holm=1
  BN-F vs BN-P: diff=+0.0035 p_holm=1
  BN-F vs AdaBN: diff=+0.0038 p_holm=1
  BN-F vs IN-Adapt: diff=+0.0009 p_holm=1
  BN-P vs AdaBN: diff=+0.0004 p_holm=1
  BN-P vs IN-Adapt: diff=-0.0026 p_holm=1
  AdaBN vs IN-Adapt: diff=-0.0029 p_holm=1

### in-domain / tnc / all labels: 31 blocks x 6 strategies
Friedman chi2=12.588, p=0.0276; Nemenyi CD(0.05)=1.354
Mean rank / mean macro-F1:
  BN-U      2.98 / 0.7728
  IN-Adapt  3.00 / 0.7645
  BN-LR     3.08 / 0.7728
  BN-P      3.87 / 0.7561
  BN-F      3.95 / 0.7569
  AdaBN     4.11 / 0.7563
Pairwise Wilcoxon signed-rank over blocks (Holm):
  BN-U vs BN-LR: diff=-0.0000 p_holm=1
  BN-U vs BN-F: diff=+0.0160 p_holm=0.106
  BN-U vs BN-P: diff=+0.0167 p_holm=0.127
  BN-U vs AdaBN: diff=+0.0165 p_holm=0.106
  BN-U vs IN-Adapt: diff=+0.0083 p_holm=1
  BN-LR vs BN-F: diff=+0.0160 p_holm=0.149
  BN-LR vs BN-P: diff=+0.0168 p_holm=0.127
  BN-LR vs AdaBN: diff=+0.0165 p_holm=0.127
  BN-LR vs IN-Adapt: diff=+0.0083 p_holm=1
  BN-F vs BN-P: diff=+0.0008 p_holm=1
  BN-F vs AdaBN: diff=+0.0006 p_holm=1
  BN-F vs IN-Adapt: diff=-0.0077 p_holm=1
  BN-P vs AdaBN: diff=-0.0002 p_holm=1
  BN-P vs IN-Adapt: diff=-0.0084 p_holm=1
  AdaBN vs IN-Adapt: diff=-0.0082 p_holm=1

### in-domain / tnc / 5shot: 31 blocks x 6 strategies
Friedman chi2=2.955, p=0.707; Nemenyi CD(0.05)=1.354
Mean rank / mean macro-F1:
  IN-Adapt  3.13 / 0.7030
  BN-U      3.34 / 0.7090
  BN-LR     3.37 / 0.7095
  BN-P      3.68 / 0.6947
  AdaBN     3.71 / 0.6954
  BN-F      3.77 / 0.6952
Pairwise Wilcoxon signed-rank over blocks (Holm):
  BN-U vs BN-LR: diff=-0.0004 p_holm=1
  BN-U vs BN-F: diff=+0.0139 p_holm=0.973
  BN-U vs BN-P: diff=+0.0143 p_holm=0.754
  BN-U vs AdaBN: diff=+0.0136 p_holm=1
  BN-U vs IN-Adapt: diff=+0.0061 p_holm=1
  BN-LR vs BN-F: diff=+0.0143 p_holm=1
  BN-LR vs BN-P: diff=+0.0148 p_holm=1
  BN-LR vs AdaBN: diff=+0.0140 p_holm=1
  BN-LR vs IN-Adapt: diff=+0.0065 p_holm=1
  BN-F vs BN-P: diff=+0.0005 p_holm=1
  BN-F vs AdaBN: diff=-0.0003 p_holm=1
  BN-F vs IN-Adapt: diff=-0.0078 p_holm=1
  BN-P vs AdaBN: diff=-0.0007 p_holm=1
  BN-P vs IN-Adapt: diff=-0.0083 p_holm=1
  AdaBN vs IN-Adapt: diff=-0.0075 p_holm=1

### in-domain / tnc / 10shot: 31 blocks x 6 strategies
Friedman chi2=6.343, p=0.274; Nemenyi CD(0.05)=1.354
Mean rank / mean macro-F1:
  BN-U      3.05 / 0.7673
  BN-LR     3.05 / 0.7673
  IN-Adapt  3.50 / 0.7599
  BN-P      3.73 / 0.7496
  AdaBN     3.81 / 0.7509
  BN-F      3.87 / 0.7506
Pairwise Wilcoxon signed-rank over blocks (Holm):
  BN-U vs BN-LR: diff=-0.0000 p_holm=1
  BN-U vs BN-F: diff=+0.0167 p_holm=0.399
  BN-U vs BN-P: diff=+0.0177 p_holm=0.513
  BN-U vs AdaBN: diff=+0.0164 p_holm=0.817
  BN-U vs IN-Adapt: diff=+0.0074 p_holm=1
  BN-LR vs BN-F: diff=+0.0167 p_holm=0.327
  BN-LR vs BN-P: diff=+0.0177 p_holm=0.399
  BN-LR vs AdaBN: diff=+0.0164 p_holm=0.554
  BN-LR vs IN-Adapt: diff=+0.0074 p_holm=1
  BN-F vs BN-P: diff=+0.0010 p_holm=1
  BN-F vs AdaBN: diff=-0.0003 p_holm=1
  BN-F vs IN-Adapt: diff=-0.0093 p_holm=1
  BN-P vs AdaBN: diff=-0.0013 p_holm=1
  BN-P vs IN-Adapt: diff=-0.0103 p_holm=1
  AdaBN vs IN-Adapt: diff=-0.0090 p_holm=1

### in-domain / tnc / full: 31 blocks x 6 strategies
Friedman chi2=35.193, p=1.38e-06; Nemenyi CD(0.05)=1.354
Mean rank / mean macro-F1:
  BN-U      2.52 / 0.8422
  BN-LR     2.58 / 0.8418
  IN-Adapt  3.16 / 0.8308
  BN-F      3.92 / 0.8249
  BN-P      4.31 / 0.8240
  AdaBN     4.52 / 0.8226
Pairwise Wilcoxon signed-rank over blocks (Holm):
  BN-U vs BN-LR: diff=+0.0004 p_holm=1
  BN-U vs BN-F: diff=+0.0173 p_holm=0.00788
  BN-U vs BN-P: diff=+0.0182 p_holm=0.00719
  BN-U vs AdaBN: diff=+0.0196 p_holm=0.0107
  BN-U vs IN-Adapt: diff=+0.0114 p_holm=0.821
  BN-LR vs BN-F: diff=+0.0169 p_holm=0.0114
  BN-LR vs BN-P: diff=+0.0178 p_holm=0.00788
  BN-LR vs AdaBN: diff=+0.0192 p_holm=0.0114
  BN-LR vs IN-Adapt: diff=+0.0111 p_holm=0.821
  BN-F vs BN-P: diff=+0.0009 p_holm=1
  BN-F vs AdaBN: diff=+0.0023 p_holm=1
  BN-F vs IN-Adapt: diff=-0.0059 p_holm=1
  BN-P vs AdaBN: diff=+0.0014 p_holm=1
  BN-P vs IN-Adapt: diff=-0.0067 p_holm=0.821
  AdaBN vs IN-Adapt: diff=-0.0081 p_holm=0.445

### transfer / contrastive / all labels: 8 blocks x 6 strategies
Friedman chi2=14.643, p=0.012; Nemenyi CD(0.05)=2.666
Mean rank / mean macro-F1:
  BN-U      2.25 / 0.7925
  BN-LR     2.50 / 0.7922
  IN-Adapt  2.88 / 0.7999
  AdaBN     4.00 / 0.7840
  BN-F      4.25 / 0.7782
  BN-P      5.12 / 0.7759
Pairwise Wilcoxon signed-rank over blocks (Holm):
  BN-U vs BN-LR: diff=+0.0003 p_holm=1
  BN-U vs BN-F: diff=+0.0143 p_holm=0.656
  BN-U vs BN-P: diff=+0.0166 p_holm=0.352
  BN-U vs AdaBN: diff=+0.0085 p_holm=0.984
  BN-U vs IN-Adapt: diff=-0.0074 p_holm=1
  BN-LR vs BN-F: diff=+0.0140 p_holm=0.656
  BN-LR vs BN-P: diff=+0.0163 p_holm=0.508
  BN-LR vs AdaBN: diff=+0.0082 p_holm=0.984
  BN-LR vs IN-Adapt: diff=-0.0077 p_holm=1
  BN-F vs BN-P: diff=+0.0024 p_holm=0.781
  BN-F vs AdaBN: diff=-0.0058 p_holm=1
  BN-F vs IN-Adapt: diff=-0.0217 p_holm=1
  BN-P vs AdaBN: diff=-0.0081 p_holm=0.352
  BN-P vs IN-Adapt: diff=-0.0241 p_holm=1
  AdaBN vs IN-Adapt: diff=-0.0159 p_holm=1

### transfer / contrastive / 5shot: 8 blocks x 6 strategies
Friedman chi2=17.429, p=0.00375; Nemenyi CD(0.05)=2.666
Mean rank / mean macro-F1:
  BN-U      2.12 / 0.7459
  IN-Adapt  2.38 / 0.7572
  BN-LR     3.00 / 0.7432
  AdaBN     3.62 / 0.7329
  BN-F      4.75 / 0.7203
  BN-P      5.12 / 0.7175
Pairwise Wilcoxon signed-rank over blocks (Holm):
  BN-U vs BN-LR: diff=+0.0028 p_holm=0.781
  BN-U vs BN-F: diff=+0.0257 p_holm=0.117
  BN-U vs BN-P: diff=+0.0284 p_holm=0.219
  BN-U vs AdaBN: diff=+0.0131 p_holm=0.281
  BN-U vs IN-Adapt: diff=-0.0113 p_holm=0.781
  BN-LR vs BN-F: diff=+0.0229 p_holm=0.281
  BN-LR vs BN-P: diff=+0.0257 p_holm=0.281
  BN-LR vs AdaBN: diff=+0.0103 p_holm=0.438
  BN-LR vs IN-Adapt: diff=-0.0140 p_holm=0.781
  BN-F vs BN-P: diff=+0.0028 p_holm=0.547
  BN-F vs AdaBN: diff=-0.0126 p_holm=0.281
  BN-F vs IN-Adapt: diff=-0.0369 p_holm=0.547
  BN-P vs AdaBN: diff=-0.0154 p_holm=0.219
  BN-P vs IN-Adapt: diff=-0.0397 p_holm=0.547
  AdaBN vs IN-Adapt: diff=-0.0243 p_holm=0.781

### transfer / contrastive / 10shot: 8 blocks x 6 strategies
Friedman chi2=11.429, p=0.0435; Nemenyi CD(0.05)=2.666
Mean rank / mean macro-F1:
  BN-LR     2.25 / 0.7733
  BN-U      2.50 / 0.7726
  IN-Adapt  3.25 / 0.7809
  AdaBN     4.00 / 0.7645
  BN-F      4.25 / 0.7621
  BN-P      4.75 / 0.7587
Pairwise Wilcoxon signed-rank over blocks (Holm):
  BN-U vs BN-LR: diff=-0.0007 p_holm=1
  BN-U vs BN-F: diff=+0.0104 p_holm=1
  BN-U vs BN-P: diff=+0.0138 p_holm=0.656
  BN-U vs AdaBN: diff=+0.0080 p_holm=0.547
  BN-U vs IN-Adapt: diff=-0.0084 p_holm=1
  BN-LR vs BN-F: diff=+0.0112 p_holm=1
  BN-LR vs BN-P: diff=+0.0145 p_holm=0.352
  BN-LR vs AdaBN: diff=+0.0088 p_holm=0.547
  BN-LR vs IN-Adapt: diff=-0.0076 p_holm=1
  BN-F vs BN-P: diff=+0.0034 p_holm=0.859
  BN-F vs AdaBN: diff=-0.0024 p_holm=1
  BN-F vs IN-Adapt: diff=-0.0188 p_holm=1
  BN-P vs AdaBN: diff=-0.0058 p_holm=1
  BN-P vs IN-Adapt: diff=-0.0222 p_holm=1
  AdaBN vs IN-Adapt: diff=-0.0164 p_holm=1

### transfer / contrastive / full: 8 blocks x 6 strategies
Friedman chi2=5.036, p=0.412; Nemenyi CD(0.05)=2.666
Mean rank / mean macro-F1:
  BN-LR     2.69 / 0.8601
  IN-Adapt  3.00 / 0.8617
  BN-U      3.06 / 0.8590
  BN-P      3.88 / 0.8514
  BN-F      4.12 / 0.8523
  AdaBN     4.25 / 0.8546
Pairwise Wilcoxon signed-rank over blocks (Holm):
  BN-U vs BN-LR: diff=-0.0011 p_holm=1
  BN-U vs BN-F: diff=+0.0067 p_holm=1
  BN-U vs BN-P: diff=+0.0076 p_holm=1
  BN-U vs AdaBN: diff=+0.0043 p_holm=1
  BN-U vs IN-Adapt: diff=-0.0027 p_holm=1
  BN-LR vs BN-F: diff=+0.0078 p_holm=1
  BN-LR vs BN-P: diff=+0.0087 p_holm=1
  BN-LR vs AdaBN: diff=+0.0054 p_holm=1
  BN-LR vs IN-Adapt: diff=-0.0016 p_holm=1
  BN-F vs BN-P: diff=+0.0009 p_holm=1
  BN-F vs AdaBN: diff=-0.0023 p_holm=1
  BN-F vs IN-Adapt: diff=-0.0094 p_holm=1
  BN-P vs AdaBN: diff=-0.0033 p_holm=1
  BN-P vs IN-Adapt: diff=-0.0103 p_holm=1
  AdaBN vs IN-Adapt: diff=-0.0070 p_holm=1

### transfer / tnc / all labels: 8 blocks x 6 strategies
Friedman chi2=13.714, p=0.0175; Nemenyi CD(0.05)=2.666
Mean rank / mean macro-F1:
  BN-LR     2.25 / 0.7860
  BN-U      2.50 / 0.7866
  IN-Adapt  2.88 / 0.7859
  AdaBN     4.12 / 0.7726
  BN-P      4.38 / 0.7719
  BN-F      4.88 / 0.7702
Pairwise Wilcoxon signed-rank over blocks (Holm):
  BN-U vs BN-LR: diff=+0.0006 p_holm=1
  BN-U vs BN-F: diff=+0.0164 p_holm=0.352
  BN-U vs BN-P: diff=+0.0147 p_holm=0.352
  BN-U vs AdaBN: diff=+0.0140 p_holm=0.602
  BN-U vs IN-Adapt: diff=+0.0006 p_holm=1
  BN-LR vs BN-F: diff=+0.0158 p_holm=0.352
  BN-LR vs BN-P: diff=+0.0141 p_holm=0.352
  BN-LR vs AdaBN: diff=+0.0134 p_holm=1
  BN-LR vs IN-Adapt: diff=+0.0001 p_holm=1
  BN-F vs BN-P: diff=-0.0017 p_holm=1
  BN-F vs AdaBN: diff=-0.0024 p_holm=1
  BN-F vs IN-Adapt: diff=-0.0157 p_holm=1
  BN-P vs AdaBN: diff=-0.0007 p_holm=1
  BN-P vs IN-Adapt: diff=-0.0141 p_holm=1
  AdaBN vs IN-Adapt: diff=-0.0133 p_holm=1

### transfer / tnc / 5shot: 8 blocks x 6 strategies
Friedman chi2=12.214, p=0.032; Nemenyi CD(0.05)=2.666
Mean rank / mean macro-F1:
  BN-U      2.25 / 0.7413
  BN-LR     2.25 / 0.7391
  IN-Adapt  3.62 / 0.7363
  BN-P      4.00 / 0.7273
  AdaBN     4.12 / 0.7275
  BN-F      4.75 / 0.7246
Pairwise Wilcoxon signed-rank over blocks (Holm):
  BN-U vs BN-LR: diff=+0.0021 p_holm=1
  BN-U vs BN-F: diff=+0.0167 p_holm=1
  BN-U vs BN-P: diff=+0.0140 p_holm=1
  BN-U vs AdaBN: diff=+0.0137 p_holm=1
  BN-U vs IN-Adapt: diff=+0.0050 p_holm=1
  BN-LR vs BN-F: diff=+0.0146 p_holm=1
  BN-LR vs BN-P: diff=+0.0118 p_holm=1
  BN-LR vs AdaBN: diff=+0.0116 p_holm=1
  BN-LR vs IN-Adapt: diff=+0.0029 p_holm=1
  BN-F vs BN-P: diff=-0.0027 p_holm=1
  BN-F vs AdaBN: diff=-0.0030 p_holm=1
  BN-F vs IN-Adapt: diff=-0.0117 p_holm=1
  BN-P vs AdaBN: diff=-0.0002 p_holm=1
  BN-P vs IN-Adapt: diff=-0.0090 p_holm=1
  AdaBN vs IN-Adapt: diff=-0.0087 p_holm=1

### transfer / tnc / 10shot: 8 blocks x 6 strategies
Friedman chi2=12.286, p=0.0311; Nemenyi CD(0.05)=2.666
Mean rank / mean macro-F1:
  BN-U      2.50 / 0.7634
  BN-LR     2.62 / 0.7622
  IN-Adapt  2.62 / 0.7695
  BN-P      4.12 / 0.7434
  AdaBN     4.25 / 0.7481
  BN-F      4.88 / 0.7424
Pairwise Wilcoxon signed-rank over blocks (Holm):
  BN-U vs BN-LR: diff=+0.0011 p_holm=1
  BN-U vs BN-F: diff=+0.0210 p_holm=0.234
  BN-U vs BN-P: diff=+0.0199 p_holm=0.234
  BN-U vs AdaBN: diff=+0.0152 p_holm=0.602
  BN-U vs IN-Adapt: diff=-0.0061 p_holm=1
  BN-LR vs BN-F: diff=+0.0198 p_holm=0.234
  BN-LR vs BN-P: diff=+0.0188 p_holm=0.234
  BN-LR vs AdaBN: diff=+0.0141 p_holm=1
  BN-LR vs IN-Adapt: diff=-0.0073 p_holm=1
  BN-F vs BN-P: diff=-0.0010 p_holm=1
  BN-F vs AdaBN: diff=-0.0057 p_holm=1
  BN-F vs IN-Adapt: diff=-0.0271 p_holm=1
  BN-P vs AdaBN: diff=-0.0047 p_holm=1
  BN-P vs IN-Adapt: diff=-0.0261 p_holm=1
  AdaBN vs IN-Adapt: diff=-0.0214 p_holm=1

### transfer / tnc / full: 8 blocks x 6 strategies
Friedman chi2=10.786, p=0.0558; Nemenyi CD(0.05)=2.666
Mean rank / mean macro-F1:
  BN-LR     2.12 / 0.8566
  BN-U      2.75 / 0.8550
  IN-Adapt  3.25 / 0.8520
  BN-F      4.00 / 0.8436
  BN-P      4.12 / 0.8448
  AdaBN     4.75 / 0.8420
Pairwise Wilcoxon signed-rank over blocks (Holm):
  BN-U vs BN-LR: diff=-0.0016 p_holm=1
  BN-U vs BN-F: diff=+0.0114 p_holm=1
  BN-U vs BN-P: diff=+0.0102 p_holm=1
  BN-U vs AdaBN: diff=+0.0130 p_holm=1
  BN-U vs IN-Adapt: diff=+0.0030 p_holm=1
  BN-LR vs BN-F: diff=+0.0130 p_holm=1
  BN-LR vs BN-P: diff=+0.0118 p_holm=1
  BN-LR vs AdaBN: diff=+0.0145 p_holm=1
  BN-LR vs IN-Adapt: diff=+0.0046 p_holm=1
  BN-F vs BN-P: diff=-0.0012 p_holm=1
  BN-F vs AdaBN: diff=+0.0016 p_holm=1
  BN-F vs IN-Adapt: diff=-0.0084 p_holm=1
  BN-P vs AdaBN: diff=+0.0028 p_holm=1
  BN-P vs IN-Adapt: diff=-0.0071 p_holm=1
  AdaBN vs IN-Adapt: diff=-0.0099 p_holm=1
