"""Tests for CLI entry point"""
import pytest
from src.main import create_parser

def test_parser_scan():
    parser = create_parser()
    args = parser.parse_args(["scan"])
    assert args.command == "scan"

def test_parser_analyze():
    parser = create_parser()
    args = parser.parse_args(["analyze"])
    assert args.command == "analyze"

def test_parser_report():
    parser = create_parser()
    args = parser.parse_args(["report"])
    assert args.command == "report"

def test_parser_daemon():
    parser = create_parser()
    args = parser.parse_args(["daemon"])
    assert args.command == "daemon"
