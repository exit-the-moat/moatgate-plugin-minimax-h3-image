# moatgate-plugin-minimax-h3-image

Moatgate plugin for **MiniMax-H3-Image** (50B DiT + 32B Qwen3-VL TE, native 16.8 MP / 2048² text-to-image & multi-reference editing) on 1, 2, or 4 Tenstorrent Blackhole `p150a` cards.

## Licensing & Weight Policy
- **Zero weights shipped:** This plugin ships **only** the runner adapter and local Blackhole quantization/conversion tooling (`adapter/quantize.py`). Neither Moatgate nor Exit the Moat hosts or redistributes MiniMax weights (original or quantized).
- **Direct Hugging Face download & user responsibility:** Clicking **Accept, download & quantize** in Moatgate downloads `MiniMaxAI/MiniMax-H3-Image` directly from Hugging Face onto your own hardware and runs local BF8/BF4 quantization + 43.7 MB AdaLN LUT precomputation into your private cache volume. You are solely responsible for complying with the MiniMax H3 Community License, territorial restrictions, and obtaining MiniMax authorization where required.
