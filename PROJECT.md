
The objective of this project is to take video media files, mostly TV shows or movies and create a consumable package for an LLM agent to consume them.

# The products should be:

Subtitle transaction with speakers identified, with time codes.
Important frame panels, with time codes.

Basically, we would be turning a movie into a graphic novel.

So there are two big challenges:

1) Identify speakers.  We need to know who is speaking lines so that a text based LLM can follow the dialog.  We can use voice prints to classify speakers
and will need some other clue to make a positive ID.  More concrete, a matching voice print can be assumed to be a single speaker and once we have a positive ID
of that speaker in any scene, we know it is them in all the others.

We should preserve this voice matching data across episodes.  For example, once we know what Dax in Deep Space 9 sounds like, we can identify Dax in all episodes.

A concept for this might be to do a call into Gemini with a frame that seems to have one character, presumably the speaker and ask "who is this?" or "who spoke the line <line> in <media name>"
This would be fine as long as we are doing this only a small number of times per input file.

2) Identify key frames of interest.


# Results

The output should also be human reviewable, like as a basic HTML page for example.

The output should be one that is easy for an agent harness tool system to page through, one chunk at a time, whatever that means.  This could be an image with four key frames
in a layout and then the associated dialog.

