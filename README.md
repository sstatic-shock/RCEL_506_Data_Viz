# AI Data Centers in Argentina: who sets the agenda, how the public reacts

RCEL 506 final project, Rice University. Team: Facundo Montero, Clara Lucca and John Mwungeli.

Streamlit app: https://rcel506dataviz-qq2eappmdwecmqy4kdqwmmk.streamlit.app/

## Business problem

Data centers need energy, water and political support. In Argentina the announcements (Stargate-style projects, the RIGI investment regime, Vaca Muerta gas) are being discussed on X every day. A company or an agency that wants to build here needs to know two things: who is shaping the conversation, and how the public is reacting to it.

We collected tweets about data centers in Argentina and split the accounts into two voices:

- **Agenda-Setters**: news outlet posts and verified opinion accounts.
- **Public Reaction**: people who reply to, quote or debate the news, and general public accounts.

## What we did

1. **Collect.** A daily scraper runs the X searches and stores every tweet it finds in a Supabase table (`dc_tweets_raw`). The CSV export is in this repo.
2. **Clean.** The cleaning funnel goes from 5,698 raw tweets to 4,674 after removing bots (77), short texts (323), off-topic tweets (595) and duplicates (29). Keeping Spanish tweets with enough text after cleaning gives 3,308, and removing near-duplicates (cosine similarity above 0.8) leaves 3,258.
3. **Represent.** Spanish text is lemmatized with spaCy and turned into TF-IDF vectors (6,512 terms: single words and two-word phrases).
4. **Explore the structure.** Centered PCA with 50 components, then UMAP to draw a 2D map of the tweets.
5. **Find topics.** LDA with k = 5, chosen by UMass coherence among k = 4 to 8.
6. **Measure tone.** Sentiment (negative, neutral, positive) with pysentimiento, a classifier trained on Spanish tweets.
7. **Compare the voices.** Reach, intensity and engagement of the 15 most common terms, split by Agenda-Setters and Public Reaction.

## Key findings

- **The tone is mostly negative.** Of 3,258 tweets, 50.7% are negative, 39.3% neutral and 10.0% positive. Net sentiment (positive minus negative) is -40.7%.
- **The most negative topic is political.** Topic 5 (Super RIGI, Milei, government, Peter Thiel) has 673 tweets and a net sentiment of -60.9%. The other four topics are AI investment announcements (OpenAI, Stargate), water and infrastructure, energy and gas (Vaca Muerta), and Patagonia and nuclear power.
- **PCA is only a first look.** PC1 and PC2 together explain 1.08% of the variance and all 50 components 11.46%, which is normal for sparse short texts. The 2D maps are used to explore, not to conclude.
- **The two voices use different words.** Counting mentions per 1,000 words (so the longer outlet tweets do not dominate), `patagonia`, `agua`, `milei`, `gobierno` and `vaca_muerta` lean toward Public Reaction. `tecnologico`, `infraestructura` and `openai` lean toward Agenda-Setters. `rigi` and `energia` are used about equally.
- **Outlets reach more people, the public engages more per view.** Agenda-Setters account for 84.7% of all views but their engagement rate is 2.12%, against 3.05% for Public Reaction. Across the whole corpus the rate is 2.26%. `rigi` has the highest rate among the top 15 terms (3.20%) and `infraestructura` the lowest (1.55%).

What this means for a project sponsor: investment and technology language comes mostly from outlets and gets little conversation, while water, Patagonia and politics come from the public and carry the negative tone.

## Midterm feedback and what changed

The table below records each midterm critique and the change in this final version.

| Midterm feedback | What we changed |
|---|---|
| Show what the data looks like | The corpus view remains in the deck: 3,258 Spanish tweets, split into Agenda-Setters and Public Reaction. |
| Language must match the audience | The presentation is in English. Bubble-chart terms include English translations in parentheses. |
| Make the method transparent (equations, anchors, role of bots) | TF-IDF is defined on a dedicated slide, with a sample matrix on the next one. The bubble-chart quadrants are the medians of the Top 15 terms (reach 8.46%, intensity 0.130). Noise is removed in two stages. The first stage applies the scraper's topic and Argentina-anchor rules, then the notebook's bot, short-text, off-topic and exact-duplicate filters (bots are accounts with X's Automated label, bot-like usernames, younger than 14 days, or averaging more than 150 posts per day). The second stage removes near-duplicates: any tweet whose cosine similarity to an earlier retained tweet is above 0.8 on the TF-IDF vectors (3,308 tweets to 3,258). |
| The water conclusion was not supported by the results | Water is an LDA topic (Topic 2: water, environment and infrastructure; 655 tweets; net sentiment -44.9%). In the UMAP map, water, land and public-pushback terms dominate 66-68% of direct replies and comment-section debates. |
| The heatmap palette was hard to read; consider a bubble chart | The heatmap is gone. A bubble chart compares Agenda-Setters and Public Reaction with a blue-grey-orange palette, using each voice's mentions per 1,000 words. |
| The treemap was too obvious | The main findings use the bubble chart and topic maps. |

## How to run

**In Google Colab**

1. Open `AI_Data_Centers_Argentina_Analysis.ipynb` (repo root) in Colab.
2. Upload the raw tweets CSV from this repo to the session files.
3. Run all cells. The setup cell installs `squarify`, `pysentimiento` and the Spanish spaCy model. Sentiment scoring is the slowest step (about 1 to 2 minutes on CPU).
4. Tables and charts are written to the `outputs/` folder.

**Locally**

```
pip install -r requirements-notebook.txt
jupyter notebook AI_Data_Centers_Argentina_Analysis.ipynb
```

Put the raw tweets CSV in the folder you launch from, or change `INPUT_FILE` in the setup cell. The Streamlit app runs with `pip install -r requirements.txt` and `streamlit run` on the app script in the repo root.

## Dataset

The raw tweets CSV in this repo is the export of the Supabase table `dc_tweets_raw`: one row per collected tweet, with text, author fields, engagement counts and the raw JSON. The tweets in the analysis are dated from 3 December 2024 to 30 November 2026, and they were collected by the scraper in `ftm2-rice/Sentiment_analysis_repo`. The notebook applies all filters itself, so the file is the untouched raw data.

Source table in Supabase (project members only): [dc_tweets_raw](https://supabase.com/dashboard/project/vratrduscknivoxbrfww/editor/17633?schema=public). Anyone without access can use the CSV in this repo, which is the same data.
