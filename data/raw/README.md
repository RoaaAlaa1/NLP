# Example dataset format

This directory should contain your raw dataset file.

## Supported Formats

### CSV Format
```csv
text,label,rewritten
"You're so stupid!",toxic,"I think there's a misunderstanding here."
"Do it now or else!",manipulative,"Could you please help with this when you have time?"
"Thank you for your help.",normal,
```

### JSON Format
```json
[
  {
    "text": "You're so stupid!",
    "label": "toxic",
    "rewritten": "I think there's a misunderstanding here."
  },
  {
    "text": "Do it now or else!",
    "label": "manipulative",
    "rewritten": "Could you please help with this when you have time?"
  },
  {
    "text": "Thank you for your help.",
    "label": "normal"
  }
]
```

## Required Columns

- **text**: The original text
- **label**: The class label (normal, toxic, or manipulative)
- **rewritten**: (Required for toxic/manipulative) The rewritten version in normal tone

## Notes

- Only toxic and manipulative examples need a 'rewritten' column
- Normal examples don't need rewriting
- The model will be trained on toxic/manipulative → rewritten pairs
