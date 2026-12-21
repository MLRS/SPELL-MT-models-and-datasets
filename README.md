# SPELL-MT models & datasets

## Models
Contains a pipline.py file which calls our best performing [Hugging Face model](https://huggingface.co/MLRS/spell-mt-unified)(F_0.5 of 0.6756).

## Datasets
The following datasets are available:

| Dataset         | split | nb. sentences | nb. sentences with mistakes | % sentences with mistakes | nb. tokens | nb changed tokens | % changed tokens |
| --------------- | ----- | ------------- | --------------------------- | ------------------------- | ---------- | ----------------- | ---------------- |
| kotbafilbut_1   | train | 2757          | 1003                        | 36.3801                   | 52400      | 1730              | 3.3015           |
| kotbafilbut_1   | dev   | 920           | 325                         | 35.3261                   | 17025      | 514               | 3.0191           |
| kotbafilbut_1   | test  | 918           | 321                         | 34.9673                   | 17077      | 575               | 3.3671           |
| kotbafilbut_2   | train | 3739          | 739                         | 19.7646                   | 67277      | 1120              | 1.6648           |
| kotbafilbut_2   | dev   | 1869          | 369                         | 19.7432                   | 34105      | 546               | 1.6009           |
| kotbafilbut_2   | test  | 1869          | 373                         | 19.9572                   | 33194      | 555               | 1.6720           |
| MV2050          | train | 1164          | 557                         | 47.8522                   | 29663      | 928               | 3.1285           |
| MV2050          | dev   | 386           | 174                         | 45.0777                   | 9345       | 289               | 3.0926           |
| MV2050          | test  | 388           | 199                         | 51.2887                   | 9960       | 309               | 3.1024           |
| type A Balanced | train | 20000         | 10000                       | 50%                       | 569678     | 12355             | 2.1688           |
| type A Balanced | dev   | 10000         | 5000                        | 50%                       | 285871     | 6236              | 2.2112           |
| type A Balanced | test  | 10000         | 5000                        | 50%                       | 282470     | 6246              | 2.1814           |



## Acknowledgements

The SPELL-MT project is funded by Xjenza Malta and the Malta Digital Innovation Authority through the ‘R&I Thematic Programmes: Digital Technologies Programme’. SPELL-MT (Grant No. DTP-2025-06) aims to develop and release open-source datasets and models to enable spell-checking tools for the Maltese language.

Visit the [SPELL-MT website](https://nlpgroup.research.um.edu.mt/spell-mt/) for more information.
