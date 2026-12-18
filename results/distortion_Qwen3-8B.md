# Reconstruction distortion (relative MSE = ||x_hat-x||^2 / ||x||^2)

| data | avg bits | codec | split | search | K/V bits | key relMSE | value relMSE | key cos | value cos |
|---|---|---|---|---|---|---|---|---|---|
| gaussian | 2 | hq | key_heavy | candidate | 3/1 | 0.02982 | 0.36007 | 0.98508 | 0.79975 |
| gaussian | 2 | hq | key_heavy | exhaustive | 3/1 | 0.02982 | 0.36007 | 0.98509 | 0.79975 |
| gaussian | 2 | hq | balanced | exhaustive | 2/2 | 0.11037 | 0.10662 | 0.94483 | 0.94516 |
| gaussian | 2 | hq_scalar | key_heavy | exhaustive | 3/1 | 0.03397 | 0.36026 | 0.98301 | 0.79962 |
| gaussian | 2 | hq_scalar | balanced | exhaustive | 2/2 | 0.11851 | 0.11474 | 0.94076 | 0.94083 |
| gaussian | 2 | tq | balanced | exhaustive | 2/2 | 0.11436 | 0.11474 | 0.94106 | 0.94083 |
| gaussian | 3 | hq | key_heavy | candidate | 4/2 | 0.00787 | 0.10662 | 0.99607 | 0.94516 |
| gaussian | 3 | hq | key_heavy | exhaustive | 4/2 | 0.00786 | 0.10662 | 0.99607 | 0.94516 |
| gaussian | 3 | hq | balanced | exhaustive | 3/3 | 0.02982 | 0.02914 | 0.98509 | 0.98532 |
| gaussian | 3 | hq_scalar | key_heavy | exhaustive | 4/2 | 0.00927 | 0.11474 | 0.99536 | 0.94083 |
| gaussian | 3 | hq_scalar | balanced | exhaustive | 3/3 | 0.03397 | 0.03293 | 0.98301 | 0.98339 |
| gaussian | 3 | tq | balanced | exhaustive | 3/3 | 0.03293 | 0.03299 | 0.98340 | 0.98335 |
| gaussian | 4 | hq | key_heavy | candidate | 5/3 | 0.00225 | 0.02914 | 0.99888 | 0.98532 |
| gaussian | 4 | hq | key_heavy | exhaustive | 5/3 | 0.00223 | 0.02914 | 0.99888 | 0.98532 |
| gaussian | 4 | hq | balanced | exhaustive | 4/4 | 0.00786 | 0.00767 | 0.99607 | 0.99616 |
| gaussian | 4 | hq_scalar | key_heavy | exhaustive | 5/3 | 0.00268 | 0.03293 | 0.99866 | 0.98339 |
| gaussian | 4 | hq_scalar | balanced | exhaustive | 4/4 | 0.00927 | 0.00897 | 0.99536 | 0.99550 |
| gaussian | 4 | tq | balanced | exhaustive | 4/4 | 0.00898 | 0.00899 | 0.99550 | 0.99549 |
| heavy_tailed_outliers | 2 | hq | key_heavy | candidate | 3/1 | 0.02742 | 0.36737 | 0.98599 | 0.79686 |
| heavy_tailed_outliers | 2 | hq | key_heavy | exhaustive | 3/1 | 0.02742 | 0.36737 | 0.98599 | 0.79686 |
| heavy_tailed_outliers | 2 | hq | balanced | exhaustive | 2/2 | 0.11232 | 0.10731 | 0.94403 | 0.94489 |
| heavy_tailed_outliers | 2 | hq_scalar | key_heavy | exhaustive | 3/1 | 0.03031 | 0.35883 | 0.98448 | 0.80007 |
| heavy_tailed_outliers | 2 | hq_scalar | balanced | exhaustive | 2/2 | 0.11984 | 0.11330 | 0.94015 | 0.94129 |
| heavy_tailed_outliers | 2 | tq | balanced | exhaustive | 2/2 | 0.11550 | 0.11330 | 0.94049 | 0.94129 |
| heavy_tailed_outliers | 3 | hq | key_heavy | candidate | 4/2 | 0.00713 | 0.10731 | 0.99634 | 0.94489 |
| heavy_tailed_outliers | 3 | hq | key_heavy | exhaustive | 4/2 | 0.00713 | 0.10731 | 0.99634 | 0.94489 |
| heavy_tailed_outliers | 3 | hq | balanced | exhaustive | 3/3 | 0.02742 | 0.02786 | 0.98599 | 0.98575 |
| heavy_tailed_outliers | 3 | hq_scalar | key_heavy | exhaustive | 4/2 | 0.00788 | 0.11330 | 0.99592 | 0.94129 |
| heavy_tailed_outliers | 3 | hq_scalar | balanced | exhaustive | 3/3 | 0.03031 | 0.03112 | 0.98448 | 0.98400 |
| heavy_tailed_outliers | 3 | tq | balanced | exhaustive | 3/3 | 0.03355 | 0.03253 | 0.98315 | 0.98349 |
| heavy_tailed_outliers | 4 | hq | key_heavy | candidate | 5/3 | 0.00197 | 0.02786 | 0.99898 | 0.98575 |
| heavy_tailed_outliers | 4 | hq | key_heavy | exhaustive | 5/3 | 0.00195 | 0.02786 | 0.99899 | 0.98575 |
| heavy_tailed_outliers | 4 | hq | balanced | exhaustive | 4/4 | 0.00713 | 0.00727 | 0.99634 | 0.99628 |
| heavy_tailed_outliers | 4 | hq_scalar | key_heavy | exhaustive | 5/3 | 0.00230 | 0.03112 | 0.99881 | 0.98400 |
| heavy_tailed_outliers | 4 | hq_scalar | balanced | exhaustive | 4/4 | 0.00788 | 0.00834 | 0.99592 | 0.99572 |
| heavy_tailed_outliers | 4 | tq | balanced | exhaustive | 4/4 | 0.00922 | 0.00878 | 0.99541 | 0.99555 |
