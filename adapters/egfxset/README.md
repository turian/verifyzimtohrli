# A private EGFxSet v1 staging draft

We examine one published hardware effect for the
[real-audio inventory](https://github.com/turian/verifyzimtohrli/issues/6).
Hegel Pedroza, Gerardo Meza and Iran R. Roman describe replaying the
clean guitar takes through effects hardware in
[§2 of their ISMIR 2022 paper](https://archives.ismir.net/ismir2022/latebreaking/000006.pdf#page=2).
We match each **Clean** note with **TapeEcho** by pickup, string and fret.
The paper reports 5 pickup settings, 6 strings and 23 positions per string.
We require the full one-to-one correspondence. These nominally five-second
notes cannot fill the eight-second throughput batch.

## Evidence and use

Under the [EGFxSet v1.0 deposit](https://zenodo.org/records/7044411)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), we retain
the creators' credit and record our decoding. We use the
[linked mirdata loader](https://github.com/mir-dataset-loaders/mirdata/blob/8915fe4b54b7ae03ca64b466a802ea2aef464a67/mirdata/datasets/egfxset.py),
[index generator](https://github.com/mir-dataset-loaders/mirdata/blob/8915fe4b54b7ae03ca64b466a802ea2aef464a67/scripts/make_egfxset_index.py)
and [two example rows](https://github.com/mir-dataset-loaders/mirdata/blob/8915fe4b54b7ae03ca64b466a802ea2aef464a67/tests/indexes/egfxset_index_1.0_sample.json)
to interpret the [version 1 index](https://zenodo.org/records/13930501).
The examples describe different notes. They provide no complete pair.

On a permitted private worker we supply the unmodified `Clean.zip`,
`TapeEcho.zip` and `egfxset_index_1.json` in one directory. We keep
inputs and outputs outside repositories, logs, caches and shared artifacts.
We use an empty, access-controlled parent for the new destination.

```sh
python3 -I -B adapters/egfxset/stage.py --private-verification "$INPUT" "$NEW_STAGE"
```

We check the published MD5s of both ZIPs, the index and each selected
member. We never extract by member name. We preserve both WAVs and
decode packed 48 kHz signed PCM24 by dividing by 2²³, preserving native
length and channel order. Unequal shapes fail. We write SHA-256-addressed
originals, channel-major binary32 samples and mapping evidence alongside
`draft-grants.json` for [real-v2 review](../../docs/confirmation.md).
The MD5s check correspondence with published metadata. We still need
independent SHA-256 pins for the freeze.

We keep the guitarist in one group with unknown tuning overlap.
We leave rights review, alignment, duplicate analysis, selection and
split to the independent worker. We create no plan or scores. The
[offline controls](test_stage.py) run with
`python3 -I -B adapters/egfxset/test_stage.py`. They use small mechanical
sample words and public metadata only. We have yet to check the complete
index, archives or recordings. We count zero qualified pairs here.
