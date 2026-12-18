import json
import os
from typing import Literal

import dspy
import wikipedia
from dotenv import load_dotenv

load_dotenv()
api_key = os.environ.get("OPENAI_API_KEY")

# Pass the key explicitly...
lm = dspy.LM("openai/gpt-4o", api_key=api_key)

dspy.configure(lm=lm)

Season = Literal["spring", "summer", "autumn", "winter"]


class HaikuBot(dspy.Signature):
    """
    Write a classical haiku given the provided inputs.
    """

    location: str = dspy.InputField(desc="The setting of the poem")
    mood: str = dspy.InputField()
    season: str = dspy.InputField()
    haiku: str = dspy.OutputField(
        desc="Don't mention season (like spring, summer, autumn, winter, fall) in the haiku"
    )
    # explanationOnWeather: str = dspy.OutputField()


def wikipedia_search(query: str) -> list[str]:
    """Search Wikipedia for the given query and return a list of page titles."""
    return wikipedia.search(query)


def get_wikipedia_page(title: str) -> str:
    """Get the content of a Wikipedia page given its title."""
    return wikipedia.page(title).content


# bot = dspy.ReAct(HaikuBot, tools=[wikipedia_search, get_wikipedia_page], max_iters=5)
# result = bot(location="Camp Meeker", mood="pensive", season="summer")
# print(result.haiku, "\n explanation: ", result.explanationOnWeather)


class HaikuSignature(dspy.Signature):
    location: str = dspy.InputField()
    season: str = dspy.InputField()
    mood: str = dspy.InputField()
    num_haikus: int = dspy.InputField()
    haikus: list[str] = dspy.OutputField()


class HaikuChain(dspy.Signature):
    location: str = dspy.InputField()
    season: str = dspy.InputField()
    mood: str = dspy.InputField()
    candidates: list[str] = dspy.InputField()
    most_evocative_index: int = dspy.OutputField()


class HaikuEnsemble(dspy.Module):
    def __init__(self, n: int = 3):
        super().__init__()
        self.n = n
        # Module 1 generates several haikus
        self.writer = dspy.ReAct(
            HaikuSignature, tools=[wikipedia_search, get_wikipedia_page], max_iters=5
        )
        # Module 2 picks the most evocative
        self.judge = dspy.ChainOfThought(
            "location, season, mood, candidates: list[str] -> most_evocative_index: int",
        )

    def forward(self, location: str, season: str, mood: str):
        candidates = self.writer(
            location=location,
            season=season,
            mood=mood,
            num_haikus=self.n,
        ).haikus

        # Call a much larger model to evaluate our haikus
        with dspy.context(lm=dspy.LM("openai/gpt-6-luna")):
            verdict = self.judge(
                location=location,
                season=season,
                mood=mood,
                candidates=candidates,
            )

        return dspy.Prediction(
            haiku=candidates[verdict.most_evocative_index],
            candidates=candidates,
            reasoning=verdict.reasoning,
        )


# ensemble = HaikuEnsemble(n=3)
# result = ensemble(location="Bodega Bay", season="autumn", mood="inspired")
# print(result)

examples = []
with open("haiku_examples.jsonl") as f:
    for line in f:
        row = json.loads(line)
        examples.append(
            dspy.Example(
                location=row["location"],
                season=row["season"],
                mood=row["mood"],
            ).with_inputs("location", "season", "mood")
        )

n = len(examples)
train_end = int(n * 0.75)
val_end = int(n * 0.875)
train, val, test = examples[:train_end], examples[train_end:val_end], examples[val_end:]


# example is the input from jsonl like `location` or `mood`
# prediction is the output where we access `.haiku`
def haiku_score(example, prediction) -> float:
    """
    Penalize verbatim use of the input season string.
    A haiku should evoke the season through imagery, not name it
    directly.
    """
    text = prediction.haiku.lower()
    if example.season.strip().lower() in text:
        return 0.0
    return 1.0


# either:
# 1) use gpt-4o model from dspy.configure() or
# 2) use a different one with effort set like below
with dspy.context(lm=dspy.LM("openai/gpt-6-luna", reasoning_effort="medium")):
    haiku_bot = dspy.ReAct(
        HaikuBot, tools=[wikipedia_search, get_wikipedia_page], max_iters=5
    )

    evaluate = dspy.Evaluate(devset=val, metric=haiku_score)
    baseline_score = evaluate(haiku_bot)
    print(baseline_score)

# ensemble = HaikuEnsemble(n=3)
# baseline_score = evaluate(ensemble)
# print(baseline_score)
