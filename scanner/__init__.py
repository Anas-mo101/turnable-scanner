"""Turntable scanner: one core for the `scan` command and the GUI.

    config   settings from scanner.toml (defaults built in)
    project  one folder per scan, and what has been done to it
    steps    capture / setup / build / measure / calibrate, run as child processes with live progress
"""
ROOT = __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))
