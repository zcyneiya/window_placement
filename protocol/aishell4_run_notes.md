# Controlled layout validation

| Dataset | Layout | Windows | DER (%) | JER (%) | Count MAE | Time (s) | RTF (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| AMI-SDM test | sparse | 10139 | 15.5506 | 22.1490 | 0.1250 | 314.00 | 0.9625 |
| AMI-SDM test | o40 | 14200 | 15.5079 | 21.9650 | 0.1875 | 436.86 | 1.3391 |
| AMI-SDM test | u40 | 14200 | 15.2719 | 21.6450 | 0.1875 | 437.34 | 1.3405 |
| AMI-SDM test | dense | 20254 | 15.8375 | 21.6953 | 0.6875 | 621.20 | 1.9041 |
| AISHELL-4 test | sparse | 14247 | 11.2535 | 20.9762 | 0.4500 | 430.99 | 0.9408 |
| AISHELL-4 test | o40 | 19952 | 10.9476 | 19.0368 | 0.4000 | 600.81 | 1.3115 |
| AISHELL-4 test | u40 | 19952 | 10.7361 | 18.2921 | 0.3500 | 600.41 | 1.3106 |
| AISHELL-4 test | dense | 28463 | 10.6089 | 16.4189 | 0.4500 | 853.47 | 1.8630 |

Differences are uniform minus the comparator; positive runtime saving means uniform is faster.

| Dataset | Comparator | DER difference (pp) | JER difference (pp) | Count MAE difference | Runtime saving (%) | JER improved/tied/worse |
|---|---|---:|---:|---:|---:|---:|
| AMI-SDM test | dense | -0.5657 | -0.0503 | -0.5000 | +29.60 | 11/0/5 |
| AMI-SDM test | o40 | -0.2360 | -0.3201 | +0.0000 | -0.11 | 13/0/3 |
| AISHELL-4 test | dense | +0.1271 | +1.8732 | -0.1000 | +29.65 | 12/0/8 |
| AISHELL-4 test | o40 | -0.2116 | -0.7447 | -0.0500 | +0.07 | 11/0/9 |
