"""Language-aware text helpers for transcript-derived metrics.

Everything here runs with pure Python + regex. Optional segmenters / models
(fugashi, jieba, laya) and the Thai word list are loaded lazily and skipped when absent.
"""
