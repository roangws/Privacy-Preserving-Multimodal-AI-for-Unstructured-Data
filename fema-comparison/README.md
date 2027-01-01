# Multimodal federated split learning and FEMA

We compared an independent implementation of the single-task path in [Dong et al., 2025, Algorithm 1](https://doi.org/10.3390/s25010233) with compact FEMA. The comparison uses the same movie and sound features, samples, rotations, clients, initialization identifiers, calibration and evaluation rules. We did not recover the earlier FEMA experiments or replicate the external authors’ original datasets, hardware, encoder selection or multitask experiments.

**A constant movie prediction scored 39.44 micro-F1.** This calibration-only reference outscored both networks on average. All ten fresh movie fits of the shared alternative produced only one predicted genre set per fit. The compact network changed its decisions across movies. These experiments do not demonstrate superiority of either architecture.

[Analysis plan and timing of decisions](PLAN.md) · [Initial 80 fits](fits.csv) · [Round ledger](steps.csv) · [Initial contrasts](summary.csv) · [100 additional fits](repeat.csv) · [Additional rounds](repeat-steps.csv) · [Diagnostic contrasts](repeat-summary.csv)

## How the comparison works

The source specifies client integration, perturbations on both sides of a server representation, local downstream training and encrypted model aggregation. The implementation uses paired input streams, seven two-head integration layers with shared directional weights, a shared self-attention layer and a sum of mappings followed by layer normalization. All components are trainable. Each client retains its own encoder and Adam state. Only the downstream heads are averaged. The full fit uses independent noise of standard deviation 0.1 on both transmissions. Two controls use direct averaging at 0 or 1.0. These scales and compact dimensions are choices for this study. No privacy budget is assigned to these split procedures.

For split01 we generated one 2,048-bit Paillier key pair per worker using python-paillier, encoded the ten heads at scale 2^22 with offset 2^26 in 32-bit slots and checked every decrypted sum against a direct integer sum. Only the local simulation had access to the secret key. Real client isolation and a network deployment are outside this experiment. The controls split0 and split1 use clear model averaging.

For the shared comparison we trained the alternative end to end with one joint gradient cap and the same single-fit ideal Gaussian bound used for FEMA. The matched and joint arms use whole-vector clipping at sqrt(3) times 0.25, multiplier 10, independent client perturbations before normalization and CKKS aggregation. Under replacement of one fixed fitting record, conditional on the calibration inputs and split, the 24-step idealized accounting gives rho 0.12 and epsilon at most 2.696 at delta 0.000001. The native split protocol does not share this bound. Neither the complete collection of outputs nor a person with multiple records is protected by this calculation.

## Results and interpretation

| Protocol | Movie micro-F1 | Sound accuracy (%) |
|---|---:|---:|
| Split model, clear, SD 0 | 39.33 | 6.28 |
| Split model, encrypted, SD 0.1 | 39.33 | 6.26 |
| Split model, clear, SD 1.0 | 39.33 | 5.93 |
| Shared alternative, joint clipping | 39.34 | 2.03 |
| Adaptive FEMA, archived reference | 37.76 | 3.24 |

The final two rows share a training bound but differ in architecture and clipping. Each mean uses five movie fits or three initializations across five sound rotations. Identical aggregate scores across noise levels motivated additional tests using fresh initializations and the same cohorts. No evaluation records were used to pick thresholds. AUC is the true-label loss rank diagnostic. For personalized models, fitting records use their training client, and held-out rows use cyclic assignment. Differences can reflect client assignment as well as membership.

| New runs | Movie micro-F1 | Single prediction fits out of 10 | Sound accuracy (%) |
|---|---:|---:|---:|
| Calibration frequency only | 39.44 | By construction | 3.29 |
| Split model, encrypted | 39.27 | 8 | 6.73 |
| Shared alternative, joint clipping | 39.21 | 10 | 2.48 |
| Compact FEMA, joint clipping | 38.95 | 0 | 2.55 |
| Adaptive FEMA | 38.32 | 0 | 2.32 |

The frequency rule has access to unprotected calibration labels and no fitting records. Each repeat used the same 2,519 movies or the same five sound rotations. The shifted test rotates the two inputs together by one position while keeping labels and client slots fixed. It is one diagnostic permutation, not a significance test. Intervals use Student t quantiles for paired differences averaged over rotations within seed. The first summary subtracts each arm from adaptive FEMA. The repeat summary subtracts each arm from jointly clipped compact FEMA. The limits are conditional on the records and approximate normality. No correction for multiple exploratory comparisons was made. Rank2 gives twice the credited membership pairs with half credit for ties. An adaptive10 event in repeat-steps.csv repeats that fit's maximum addition error. Other events report the actual step maximum.

## Why the matched networks have different costs

This retrospective check uses only the two jointly clipped arms of the [diagnostic repeats](repeat-steps.csv). Both used variance 75 for each coordinate of each client's noise before division by training size. For a noise vector with d coordinates, the expected squared norm is 75d. A common single-fit bound therefore permits different total squared noise magnitudes. These ratios do not describe the adaptive or personalized split procedures.

| Task | Paired fits | Shared alternative parameters | Compact FEMA parameters | Expected squared noise norm ratio | Median payload ratio |
|---|---:|---:|---:|---:|---:|
| Movie | 10 | 6,735 | 3,895 | 1.729 | 2.000 |
| Sound | 15 | 8,535 | 10,495 | 0.813 | 1.000 |

Both ratios divide the shared alternative by compact FEMA. For each fit, sum serialized client uploads and aggregate replies over 24 updates. The median uses paired ratios by seed and rotation, with no charge for key setup or transport. Each CKKS block holds up to 4,096 coordinates. Movie training used two blocks versus one per client. Both sound networks required three. The sound ratio rounds to 1.000. These counts do not measure runtime or establish why the predictive scores differed. Run `python3 -B diagnostics.py` to check all 1,200 updates.

## Reproduction

Run from this directory. The first two commands require only Python 3.12 and the immutable base records. All verification runs require assertions enabled.

    python3 -B verify.py
    python3 -B diagnostics.py

For training, follow the [base preparation instructions](../fema-checks/rebuild/README.md). Use a Python 3.12 virtual environment with requirements.txt. The tests run on synthetic tensors. Set FEMA_TRAIN_DEV and CACHE to absolute paths to the movie and sound archives. Keep both input caches outside the public results folder.

    python3 tests.py
    output=$(mktemp -d)
    mkdir "$output/first" "$output/diagnostic"
    for task in movie sound
    do
      for job in 1 2 3 4 5
      do
        python3 compare.py "$task" "$job" "$output/first" --cache "$CACHE" || exit 1
        python3 compare.py "$task" "$job" "$output/first" --cache "$CACHE" --matched || exit 1
        python3 repeat.py "$task" "$job" "$output/diagnostic" --cache "$CACHE" || exit 1
      done
    done
    for job in 6 7 8 9 10
    do
      python3 repeat.py movie "$job" "$output/diagnostic" --cache "$CACHE" || exit 1
    done
    python3 verify.py "$output/first"
    python3 diagnostics.py "$output/diagnostic"

Each fit uses fresh perturbations. The recorded jobs ran in parallel on one Apple M5 Pro with one numerical thread per worker. These commands run sequentially and can yield different measurements. No raw inputs, predictions for individual records, model parameters, encryption keys or private editorial documents are distributed.
