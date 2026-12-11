# Fruits

MuJoCo strawberry scene on the Hackathons machine **Fruits**. A UR arm with a Robotiq EPick picks berries from a pool and drops them into two containers until each is near a target weight. The scene, the arm, and the gripper come from registry modules that are not vendored in this repo: `viam-labs:mujoco-sim` and `viam:robotiq-epick`.

The machine part is `cbf3e29e-13f8-4013-b46c-e20f4eceaaf6`. Its current config, with secrets removed, is [`machine/fruits.config.json`](machine/fruits.config.json).

## Module

`hackathons:fruits` provides three models:

| Model | Resource | What it does |
| --- | --- | --- |
| `hackathons:fruits:generic-service` | `code-1` | Picks a detected berry and drops it in the lighter punnet that is not full yet. [`src/models/generic_service.py`](src/models/generic_service.py) |
| `hackathons:fruits:sensor` | `container-weights` | Reads both scales in grams and can scatter a random berry split into the punnets. [`src/models/sensor.py`](src/models/sensor.py) |
| `hackathons:fruits:simjam-test` | `simjam-test` | Resets the world and runs the task. `run_task` is still the template stub. [`src/models/simjam_test.py`](src/models/simjam_test.py) |

`machine-configs/` is the template sample for `hackathons:fruits`. The Fruits part config is [`machine/fruits.config.json`](machine/fruits.config.json). `code-1` and `container-weights` in that file use the fruits models above. The separate inline modules are no longer in the config.

Berry masses still disagree. `DEFAULT_BERRIES` in the pick service is the 7–20 g table. `BERRY_G` in the sensor is a different integer table, and the `sim-world` prop masses in the config are the mesh volumes (up to about 46 g). Both containers are 50 g.

## Hot reload onto Fruits

From the repo root, cloud-build `hackathons:fruits` and restart it on the part:

```sh
viam module reload --part-id cbf3e29e-13f8-4013-b46c-e20f4eceaaf6
```

Build locally with `./setup.sh && ./build.sh`.

## Cut a versioned release

`hackathons:fruits` `0.0.2` is the version pinned in [`machine/fruits.config.json`](machine/fruits.config.json). The next release is a tag with no `v` prefix.

Manual cloud build from this directory:

```sh
viam module build start --version 0.0.2 --from-source --wait
```

Then set that version on the `hackathons_fruits` module entry in the part config.

A GitHub Actions workflow is proposed in [`.github/workflows/viam-build.yml`](.github/workflows/viam-build.yml). It uses `viamrobotics/build-action` and runs when a version tag is pushed. It stays off until that file is on the default branch and the repo has Actions secrets `viam_key_id` and `viam_key_value` (an organization API key for Hackathons, not a key committed here). The workflow publishes the root module only.

```sh
git tag 0.0.2
git push origin 0.0.2
```

## License

Apache-2.0. See [LICENSE](LICENSE).
