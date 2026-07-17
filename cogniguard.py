"""
==========================================================
CogniGuard-ML

Main Framework

Author:
SK Fahim Sadik
==========================================================
"""

from src.pipeline.pipeline_manager import PipelineManager


def main():

    manager = PipelineManager()

    manager.run()


if __name__ == "__main__":

    main()