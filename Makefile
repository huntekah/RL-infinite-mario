.PHONY: run-game clean stop-services check-deps train test test-e2e

check-deps:
	@command -v uv >/dev/null 2>&1 || (echo "Error: uv not found. Install with: curl -LsSf https://astral.sh/uv/install.sh | sh" && exit 1)
	@which npm >/dev/null 2>&1 || (echo "Error: npm not found. Install Node.js first." && exit 1)

run-game: check-deps start-services
	@echo "Both services are running. Press Ctrl+C to stop."
	wait

start-services: check-deps
	@mkdir -p backend/data
	@-pkill -f "uvicorn src.main:app" 2>/dev/null || true
	@-pkill -f "vite" 2>/dev/null || true
	@sleep 0.5
	@echo "Starting backend (FastAPI on http://localhost:8000)..."
	@cd backend && uv run python -m uvicorn src.main:app --reload --port 8000 &
	@echo "Starting frontend (Vite dev server, check terminal for actual port)..."
	@cd frontend && npm run dev &

stop-services:
	@echo "Stopping services..."
	@-pkill -f "uvicorn src.main:app" 2>/dev/null || true
	@-pkill -f "vite" 2>/dev/null || true
	@echo "Services stopped."

train:
	@echo "Training PPO with 8 parallel Marios (500k steps)..."
	@cd backend && uv run python -m src.train --n-envs 8 --total-timesteps 500000

train-fast:
	@echo "Quick training run (100k steps, 4 Marios)..."
	@cd backend && uv run python -m src.train --n-envs 4 --total-timesteps 100000

train-long:
	@echo "Long training run (2M steps, 16 Marios)..."
	@cd backend && uv run python -m src.train --n-envs 16 --total-timesteps 2000000

train-dreamer:
	@echo "Training R2-Dreamer (auto-detects MPS, resumes checkpoint)..."
	@cd r2dreamer && uv run python run_train.py

train-dreamer-long:
	@echo "Training R2-Dreamer long run..."
	@cd r2dreamer && uv run python run_train.py --steps 50000

train-dreamer-scratch:
	@echo "Training R2-Dreamer from scratch..."
	@cd r2dreamer && uv run python run_train.py --from-scratch

test-mps:
	@echo "Smoke-testing MPS (Metal GPU) vs CPU..."
	@cd r2dreamer && uv run python test_mps_smoke.py

test:
	@echo "Running backend tests..."
	@cd backend && uv run python tests/test_score_and_state.py
	@cd backend && uv run python -c "from tests.test_physics import test_tap_jump_height, test_hold_jump_height, test_gravity_pulls_down, test_mario_stays_on_ground; test_tap_jump_height(); test_hold_jump_height(); test_gravity_pulls_down(); test_mario_stays_on_ground(); print('Physics OK')"
	@cd backend && uv run python -c "from tests.test_map_generator import test_generate_chunk_basic, test_deterministic_chunks_with_seed; test_generate_chunk_basic(); test_deterministic_chunks_with_seed(); print('Map generator OK')"
	@echo "All tests passed."

test-e2e:
	@echo "Running Phase 7 e2e training verification..."
	@cd backend && uv run python -m pytest tests/test_e2e_training.py tests/test_live_game_compat.py -v

clean: stop-services
	@rm -rf backend/data/*
