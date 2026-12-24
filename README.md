# BUMP.

<p align="center"><img src="media/bump.gif" width="720" alt="Evolved bumper-car crews: a Viper camps in the Jackals' vault and robs their Core at the buzzer"></p>

I've been evolving bumper cars.

Crews of three share a vault, and they're scored almost entirely on what's in it at the final whistle. Nobody tells them how to get it. 14,000 generations in, they drag Cores home, plant cursed Hexes on each other, camp in rival vaults, and rob them at the buzzer.

Every car is a small attention network, evolved with neuroevolution on a single CPU spot VM. The arena is a deterministic Rust sim compiled to WebAssembly, so every match replays frame-for-frame in the browser, and you can jump in and drive against them.

Nothing in the clip is staged. The robbery is one real match, found by scanning 4,000 of them and replayed exactly. [Full clip (mp4)](media/bump.mp4)

```sh
python3 -m http.server -d web 8642    # then open http://127.0.0.1:8642
```

The current crews ship in `web/champions/`. The original PPO version of this repo lives on the [`legacy`](../../tree/legacy) branch.
