# Project 3: AI Recommendation Logic — Tech Stack Recommender

**DecodeLabs Industrial Training Kit — Intern Project**

## Goal
Build a content-based recommendation system that matches a user's skills to the most relevant job roles/tech stacks, using pure similarity logic (no neural networks, no collaborative filtering, no large historical user datasets required).

## How It Works
This project uses **Content-Based Filtering**: instead of relying on what other users liked (Collaborative Filtering), it directly compares the user's stated skills against each job role's required skills.

## Dataset
**`raw_skills.csv`** — 12 job roles, each mapped to a list of associated skills (e.g., Data Scientist → Python, SQL, Machine Learning, Data Analysis, Statistics, Pandas).

## Pipeline (Input → Process → Output)

1. **Ingestion** — capture at least 3 skills from the user via terminal input
2. **Vectorization** — convert both the user's skills and every job role's skills into TF-IDF vectors using a shared vocabulary
   - **TF (Term Frequency):** how often a skill appears in a role's description
   - **IDF (Inverse Document Frequency):** penalizes generic/common skills, rewards specific/rare ones
3. **Scoring** — calculate Cosine Similarity between the user's vector and every job role's vector
   - Score of 1.0 = perfectly aligned skills
   - Score of 0.0 = no shared skills at all
4. **Sorting** — rank all job roles from highest to lowest similarity score
5. **Filtering** — return only the Top 3 highest-scoring matches, to avoid overwhelming the user with choices

## Why Cosine Similarity (not Euclidean Distance)?
Cosine similarity measures the *angle* between two vectors rather than their raw distance, making it immune to differences in profile "length." A user with only 3 skills can still be strongly matched to a job role with 6 associated skills, as long as the skills that exist point in the same direction.

## Example Run

**Input:** `Python, SQL, Machine Learning`

**Output:**
#1: Data Scientist          — Match score: 62.9%
#2: Machine Learning Engineer — Match score: 58.6%
#3: Full Stack Developer     — Match score: 24.1%

**Edge case tested:** entering unrelated skills (e.g., `Photography, Cooking, Painting`) correctly returns a 0.0000 similarity score across all roles, and the program displays a "no meaningful matches found" message instead of a false recommendation.

## How to Run
1. Install dependencies:
pip install pandas scikit-learn
2. Run the script:
python recommender.py
3. When prompted, enter at least 3 skills separated by commas (e.g., `AWS, Docker, Kubernetes`)
4. The script will print the full similarity ranking for all 12 roles, then display your Top 3 recommended career paths with match percentages.

## Key Skills Demonstrated
- Content-based filtering vs. collaborative filtering
- Text vectorization using TF-IDF
- Similarity measurement using Cosine Similarity (and why it's preferred over Euclidean distance for this use case)
- Building a 4-step ranking pipeline: Ingestion → Scoring → Sorting → Filtering
- Handling edge cases gracefully (zero-match scenarios)