"""Unit & forensic surveillance tests for Crypto Manipulation Detector."""

import numpy as np
import pandas as pd
from scripts.benfords_law import BenfordsLawAnalyzer
from scripts.graph_analysis import CryptoGraphAnalyzer
from scripts.preprocessing import TradePreprocessor
from scripts.utils import calculate_ewma, generate_synthetic_trade_stream, load_config


def test_benfords_first_digit_and_conformity():
    assert BenfordsLawAnalyzer.extract_first_digit(0.0452) == 4
    assert BenfordsLawAnalyzer.extract_first_digit(912.3) == 9
    assert BenfordsLawAnalyzer.extract_first_digit(0.0) is None

    rng = np.random.default_rng(42)
    benford_sample = 10 ** rng.uniform(0, 4, size=1000)
    res = BenfordsLawAnalyzer().analyze_distribution(pd.Series(benford_sample))
    assert res["sample_size"] == 1000
    assert res["mad"] < 0.02


def test_wash_trading_cycle_detection_and_ewma():
    trades = pd.DataFrame([
        {"trade_id": "t1", "price": 65000.0, "seller_address": "W1", "buyer_address": "W2", "notional_usd": 50000.0},
        {"trade_id": "t2", "price": 65000.0, "seller_address": "W2", "buyer_address": "W3", "notional_usd": 50000.0},
        {"trade_id": "t3", "price": 65000.0, "seller_address": "W3", "buyer_address": "W1", "notional_usd": 50000.0},
    ])
    analyzer = CryptoGraphAnalyzer(config={"graph_analysis": {"min_cycle_volume_usd": 1000.0, "max_cycle_length": 5}})
    analyzer.build_transaction_graph(trades)
    cycles = analyzer.detect_wash_trading_cycles(max_length=4)
    assert len(cycles) >= 1

    ewma_mean, ewma_std = calculate_ewma(np.array([10.0, 12.0, 11.0, 25.0]), alpha=0.3)
    assert len(ewma_mean) == 4 and ewma_mean[-1] > ewma_mean[0]
    assert np.all(ewma_std >= 0)


def test_synthetic_stream_and_wallet_mapping():
    stream = generate_synthetic_trade_stream(num_trades=120, inject_wash_trading=True, random_seed=7)
    assert len(stream) == 120
    prep = TradePreprocessor(config=load_config())
    mapped = prep.map_wallet_entity("0x3f5ce5fbfe3e9af3971dd833d26ba9b5c936f0be")
    assert mapped["entity"] == "Binance" and mapped["type"] == "Hot Wallet"
