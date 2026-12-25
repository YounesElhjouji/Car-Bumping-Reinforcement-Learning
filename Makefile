WASM := sim/target/wasm32-unknown-unknown/release/bump_sim.wasm
PORT ?= 8642

.PHONY: web serve bench stats determinism champions

web:
	cd sim && cargo build --release --target wasm32-unknown-unknown --lib
	cp $(WASM) web/sim.wasm

serve: web
	@echo "open http://localhost:$(PORT)"
	python3 -m http.server $(PORT) -d web

bench:
	cd sim && cargo run --release --bin bench -- --secs 5 && cargo run --release --bin bench -- --secs 5 --nn

stats:
	cd sim && cargo run --release --bin bench -- --stats --cars 10

# Native and WASM must produce bit-identical matches (that's what makes replays free).
determinism: web
	cd sim && cargo build --release --bin bench --bin heist
	tools/determinism.sh

# Freeze the live crews into web/champions/ (needs tools/serve.py running).
champions:
	python3 tools/champions.py
