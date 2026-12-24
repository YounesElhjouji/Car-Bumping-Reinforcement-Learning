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
	cd sim && cargo build --release --bin bench
	@for r in 0 1 2; do for s in 1 42 1337 99999; do \
	  a=$$(sim/target/release/bench --hash $$s --cars 12 --rev $$r | sed 's/.*hash=//'); \
	  b=$$(node tools/hash.mjs $$s 12 0 $$r | sed 's/.*hash=//'); \
	  if [ "$$a" = "$$b" ]; then echo "rev $$r seed $$s  native=$$a wasm=$$b  OK"; else echo "rev $$r seed $$s  native=$$a wasm=$$b  MISMATCH"; exit 1; fi; \
	done; done
	@for s in 1 42 1337; do \
	  a=$$(sim/target/release/bench --hash $$s --cars 12 --attn | sed 's/.*hash=//'); \
	  b=$$(node tools/hash.mjs $$s 12 0 2 attn | sed 's/.*hash=//'); \
	  if [ "$$a" = "$$b" ]; then echo "attn seed $$s  native=$$a wasm=$$b  OK"; else echo "attn seed $$s  native=$$a wasm=$$b  MISMATCH"; exit 1; fi; \
	done
	cd sim && cargo build --release --bin heist
	@for s in 1 42 1337; do \
	  a=$$(sim/target/release/heist hash $$s); \
	  b=$$(node tools/hash.mjs $$s 3x3 0 2 heist | sed 's/.*hash=//'); \
	  if [ "$$a" = "$$b" ]; then echo "heist seed $$s  native=$$a wasm=$$b  OK"; else echo "heist seed $$s  native=$$a wasm=$$b  MISMATCH"; exit 1; fi; \
	  a=$$(sim/target/release/heist hash $$s --evolved); \
	  b=$$(node tools/hash.mjs $$s 3x3 0 2 heist-evolved | sed 's/.*hash=//'); \
	  if [ "$$a" = "$$b" ]; then echo "heist-evolved seed $$s  native=$$a wasm=$$b  OK"; else echo "heist-evolved seed $$s  native=$$a wasm=$$b  MISMATCH"; exit 1; fi; \
	done
	@for m in 0 1 2 3 4; do for c in 3 4; do \
	  a=$$(sim/target/release/heist hash 7 --crews $$c --map $$m --evolved); \
	  b=$$(node tools/hash.mjs 7 $${c}x3 0 2 heist-evolved $$m | sed 's/.*hash=//'); \
	  if [ "$$a" = "$$b" ]; then echo "heist map $$m crews $$c  native=$$a wasm=$$b  OK"; else echo "heist map $$m crews $$c  native=$$a wasm=$$b  MISMATCH"; exit 1; fi; \
	done; done

# Freeze the live crews into web/champions/ (needs tools/serve.py running).
champions:
	python3 tools/champions.py
