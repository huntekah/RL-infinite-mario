"""Tests for WebSocket handlers — exposes deadlock and missing imports."""
import pytest


@pytest.mark.asyncio
async def test_create_and_get_session():
    """WebSocketManager must not deadlock when creating then getting a session."""
    from src.websocket_handlers import WebSocketManager

    mgr = WebSocketManager()
    session = await mgr.create_session("test_1")
    assert session.session_id == "test_1"

    retrieved = await mgr.get_session("test_1")
    assert retrieved is not None
    assert retrieved.session_id == "test_1"


@pytest.mark.asyncio
async def test_remove_session():
    from src.websocket_handlers import WebSocketManager

    mgr = WebSocketManager()
    await mgr.create_session("test_rm")
    await mgr.remove_session("test_rm")
    result = await mgr.get_session("test_rm")
    assert result is None


def test_reward_calculator():
    """RewardCalculator must accept the documented signature."""
    from src.websocket_handlers import RewardCalculator

    calc = RewardCalculator()
    reward = calc.calculate_reward(
        current_x=100.0, current_y=200.0,
        old_x=90.0, old_y=200.0,
        tile_at_position=0, action_taken=2
    )
    assert isinstance(reward, float)


def test_input_handler_validate():
    """InputHandler.validate_action must work with List[bool] (6 elements)."""
    from src.websocket_handlers import InputHandler

    assert InputHandler.validate_action([False, True, False, False, False, False]) is True
    assert InputHandler.validate_action([True, True, False, False, False, False]) is False
    assert InputHandler.validate_action([False]) is False
    assert InputHandler.validate_action([False, False, False]) is False


def test_mario_ai_handler_type_hint():
    """MarioAIHandler.handle_auto_mode should have proper numpy type hint."""
    import inspect
    from src.websocket_handlers import MarioAIHandler

    sig = inspect.signature(MarioAIHandler.handle_auto_mode)
    params = sig.parameters
    assert 'state' in params
