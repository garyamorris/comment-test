# youtube_story_moment_grouping.py
# pip install openai numpy scikit-learn

from openai import OpenAI
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

client = OpenAI()

comments = [
    "This podcast really needs a sponsor 😅",
    "Wazza is the big man in the room, he's had more pain recently than any of the others with his managerial career but he backs his old teammate to succeed. Good on you Wayne!",
    "Wrighty SPOT ON about the FA Cup - it should all be on terrestrial TV",
    "Ian saying the hungers gone from the horses 😂😂😂 he's a national treasure",
    "If he's well by then. 😆😆😆",
    "Scholsey on a 1 episode ban after the Carrick comment!!",
    "I love Keane and Waynes mentality not taking the softness and having edge.",
    "Gary to Roy: Hang on, why do you think 1-1? Roy: Because I think they'll get 1 goal & the other team will score 🤣",
    "Anthony Gordon is probably playing 'if he's well by then!' haha!",
    "With all quality players Spurs currently have and with few good signings, I honestly think they can finish top 6 next year. Play-offs will be tough though.",
    '“Sabotage” was diabolical from wazza 🤣',
    "Jordan Henderson catching strays 😂😂😂",
    "I don't understand how someone who's responsible for hiring a new manager looked at Tudor's CV and said 'He's the One'.",
    "Roy Keane, absolutely hilarious. 😂😂",
    "That Henderson shout from Keano was hilarious 😂",
    "I agree with Roy about the illness, you're either okay or you're not",
    "ROY, I'm saying nothing about Luke Shaw. I'm just here to enjoy the show 😅",
    "36:36 resputation lol",
    "Why ya thinkin' that Gary ... ? 🤣🤣",
    "Perfectly timed, for the drive home after work",
    "Keano has a real complex about keepers.",
    "Can't wait to be Spurs on FM27 - Patrick Bamford up top with Dwight Gayle getting in behind..",
    "55:10 Hahaha The most Roy reply ever lol",
    "Keane is still bang on as a leader. Always resonates with me personally.",
    "The media have made a concertive effort over the last 15 years to minimize the cup by constantly telling us the cup is worthless",
    "I grew up watching the FA cup and found it really enjoyable.",
    "Absolutely love Wazza and Keano",
    "Whys no one asking Roy about the saipan film 😅",
    "Roy Keane is such a legend man! Makes me laugh all the time! 🤣👏",
    "Easy to say putting kinsky in was wrong in hindsight. Vicarios recent performances have been poor",
    "Great start to my morning",
    "Anthony Gordon doesn't have a history of not turning up 🤨",
    "Keane has mastered whataboutery",
    "Wow an actual episode of The Overlap...for once.",
    "Wrightys take on horses is hilarious 😂",
    "Roy, absolutely class quick come backs 👏😄",
    "Morning guys! Lets have it",
    "Roy Keane on 🔥",
    "I love the bromance between Roy and Wright 😂",
    "Spurs are going down quicker than Bonnie Blue",
    "Bright and early this morning!",
    "The legends are back",
    "Roy and Ian duo 😂😂😂😂",
    "That time of the week again 🎉",
    "Morning all! ❤️ Let's go!",
    "Wrighty's jacket zipper's gone bad, right?",
    "that zip on wrighty's jacket would drive me mad 😆",
    "Good morning all",
    "Roy and Rooney spot on",
    "Henderson the karaoke king lol",
    "7am one, love it",
    "Wazza's views on the keeper incident is so refreshing saying he would've taken him off for less",
    "Romney's face here has amazing meme potential lmao",
    "As an Aussie I'm afraid I just cannot understand Wayne Rooney. The subtitles help...but not much 🙄😆",
    "Gary was alluding for a reason roy came up with a one a piece prediction.",
    "Roy was on one today not in the mood lol",
    "Keano hates gk passing from back 😭",
    "What an episode 😂😂😂",
    "I need subtitles for Rooney lol",
    "YES! ROONEY!!! 🔥",
    "If someone's there because they good around the place, take them, but don't sacrifice someone else's place for it"
]

# These are STORY MOMENT anchors, not sentiment labels.
story_moments = {
    "rooney_delivery_and_subtitles":
        "comments reacting to Wayne Rooney's voice, delivery, accent, mumbling, or jokes about needing subtitles",
    "roy_quick_comebacks_and_blunt_humour":
        "comments reacting to Roy Keane's blunt replies, quick comebacks, sarcasm, and funny one-liners",
    "keeper_and_playing_out_from_the_back_debate":
        "comments reacting to discussion about keepers, goalkeeper mistakes, being taken off, or playing out from the back",
    "spurs_predictions_and_team_quality":
        "comments reacting to Spurs, their quality, future, league position, or jokes about how bad they are",
    "fa_cup_and_bigger_football_opinions":
        "comments reacting to wider football opinions such as the FA Cup, media narratives, manager choices, or broader football takes",
    "episode_entertainment_and_panel_chemistry":
        "comments reacting to how enjoyable, funny, or entertaining the episode was, or how good the panel chemistry was",
    "podcast_meta_release_and_format":
        "comments reacting to the podcast itself, release time, sponsor, episode timing, frequency, drive home timing, or general meta chat",
    "quoted_bits_running_jokes_and_memes":
        "comments reacting to a specific quoted line, callback, timestamp, running joke, memeable face, or repeated bit from the episode"
}

texts = comments + list(story_moments.values())

response = client.embeddings.create(
    model="text-embedding-3-large",
    input=texts
)

vectors = np.array([x.embedding for x in response.data])

comment_vectors = vectors[:len(comments)]
moment_vectors = vectors[len(comments):]
moment_names = list(story_moments.keys())

grouped = {name: [] for name in moment_names}

for comment, vec in zip(comments, comment_vectors):
    sims = cosine_similarity([vec], moment_vectors)[0]
    best_idx = int(np.argmax(sims))
    grouped[moment_names[best_idx]].append((comment, sims[best_idx]))

# Print the story moments with their evidence comments
for moment, items in grouped.items():
    if not items:
        continue

    print(f"\n=== STORY MOMENT: {moment} ({len(items)} comments) ===")
    for comment, score in sorted(items, key=lambda x: x[1], reverse=True)[:8]:
        print("-", comment)
