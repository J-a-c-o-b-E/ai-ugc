# AI UGC Video Generator

Automatically create AI character UGC videos from TikTok source videos.

## How It Works

1. **Download** - Fetches TikTok video using yt-dlp
2. **Detect** - Uses face detection + scene analysis to find UGC segments
3. **Extract** - Cuts clips and extracts first frames
4. **Generate** - Creates AI character images via Gemini
5. **Motion** - Produces final videos via Kling AI motion control

## Quick Start

### 1. Install Dependencies

```bash
pip install scenedetect yt-dlp google-generativeai httpx pyjwt flask
```

### 2. Set Up API Keys

Copy `.env.example` to `.env` and add your keys:

```bash
cp .env.example .env
```

Or set environment variables:
```bash
export GEMINI_API_KEY="your-gemini-key"
export KLING_API_KEY="your-kling-key"
export KLING_API_SECRET="your-kling-secret"
```

### 3. Create a Character

```bash
python ugc_generator.py character create "Sofia" --description "mid-20s woman
calm, poised demeanor
soft neutral gaze with a subtle closed-lip hint of a smile
deep espresso-black hair
long, straight, sleek hair
middle part
hair tucked behind the ears and flowing over the shoulders
sharp winged black eyeliner
soft brown eyeshadow
groomed natural eyebrows
matte mauve-nude lipstick
satin skin finish with subtle contouring
small silver-toned or white gold polished hoop earrings
silver-toned cuban link chain bracelet on the right wrist"
```

### 4. Process a TikTok Video

```bash
python ugc_generator.py process "https://www.tiktok.com/@user/video/123" --character Sofia
```

## Web UI

For easier use, run the web interface:

```bash
python web_ui.py
```

Then open http://localhost:5000

## CLI Commands

### Characters

```bash
# Create character
python ugc_generator.py character create "Name" --description "..."

# List characters
python ugc_generator.py character list

# Show character details
python ugc_generator.py character show "Name"
```

### Processing

```bash
# Full pipeline
python ugc_generator.py process URL --character NAME

# With explicit API keys
python ugc_generator.py process URL --character NAME \
  --gemini-key KEY \
  --kling-key KEY \
  --kling-secret SECRET

# Detection only (testing)
python ugc_generator.py detect URL
```

## Output

Generated videos are saved to:
```
/home/claude/ugc-generator/output/ugc_[job_id]_[segment].mp4
```

## Error Handling

The system handles common issues automatically:

| Issue | Auto-Fix |
|-------|----------|
| Clip < 3 seconds | Loops video to meet Kling minimum |
| Gemini watermark | Crops bottom 50px from generated images |
| No faces detected | Skips non-UGC segments |
| API rate limits | Waits and retries |

## API Details

### Gemini (Image Generation)
- Model: `gemini-2.0-flash-exp`
- Endpoint: `generativelanguage.googleapis.com/v1beta`
- Features: Image editing with character replacement

### Kling AI (Motion Video)
- Model: `kling-v1-5`
- Endpoint: `api.klingai.com/v1`
- Features: Image-to-video with motion reference

## Project Structure

```
ugc-generator/
├── ugc_generator.py    # Main pipeline
├── web_ui.py           # Flask web interface
├── .env.example        # Environment template
├── characters/         # Saved character profiles
├── temp/               # Processing workspace
└── output/             # Final generated videos
```

## Tips for Best Results

1. **Source Videos**: Choose TikToks with clear face visibility and good lighting
2. **Character Descriptions**: Be very specific - include skin tone, hair, makeup, accessories
3. **Segment Length**: Longer segments (5-10s) work better than very short clips
4. **Consistency**: Use the same character profile for a cohesive content series

## Troubleshooting

**"No UGC segments detected"**
- Video might not have clear face visibility
- Try lowering face detection threshold in Config

**"Kling task timed out"**
- Kling can take up to 10 minutes for complex videos
- Check your Kling account for usage limits

**"Gemini generation failed"**
- Ensure your Gemini key has image generation enabled
- Check if the prompt triggers content filters

## License

MIT
