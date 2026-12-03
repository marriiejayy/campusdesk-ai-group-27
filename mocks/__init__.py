"""Mock versions of every CampusDesk AI module.

Each mock has the same function name and return shape as the real module in CONTRACTS.md,
so the app can be built and tested before the real parts exist.

To swap in the real module, change one import, for example:
    from mocks.mock_classifier import predict      ->   from models.classifier import predict
    from mocks.mock_retriever import retrieve      ->   from retrieval.retriever import retrieve
    from mocks.mock_generator import answer        ->   from generation.generator import answer
    from mocks.mock_speech import transcribe       ->   from speech.transcribe import transcribe
"""
