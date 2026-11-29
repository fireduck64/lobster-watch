from lobster_watch.subtitles import parse_srt_text


SAMPLE_SRT = """1
00:00:02,486 --> 00:00:06,021
<i>♪♪ [ Man Singing "My Blue</i>
<i>     Heaven" In Japanese ]</i>

2
00:00:15,928 --> 00:00:18,105
<font size="41">{\\an1}PICARD: 
Resistance is futile.</font>

3
00:00:29,551 --> 00:00:30,900
<font size="41">{\\an1}CAPTAIN:
Red Alert.</font>

4
00:00:47,525 --> 00:00:49,397
<font size="41">{\\an1}They'’ve locked on.</font>

5
00:00:57,927 --> 00:00:59,798
<font size="41">{\\an1}[ alarm blaring]</font>

6
00:01:19,163 --> 00:01:20,962
<i>[ Man On P.A. ]</i>
<i>ATTENTION, ALL PERSONNEL.</i>

7
00:01:30,000 --> 00:01:33,000
- What is it?
- Romulans!
"""


def test_parse_srt_real_world_quirks():
    entries = parse_srt_text(SAMPLE_SRT)
    assert len(entries) == 8

    # 1. Music cue
    assert entries[0].kind == "cue"

    # 2. Named speaker prefix
    assert entries[1].kind == "dialogue"
    assert entries[1].speaker_hint == "Picard"
    assert entries[1].is_generic_hint is False
    assert entries[1].text == "Resistance is futile."

    # 3. Generic speaker prefix
    assert entries[2].kind == "dialogue"
    assert entries[2].speaker_hint == "Captain"
    assert entries[2].is_generic_hint is True
    assert entries[2].text == "Red Alert."

    # 4. Double-apostrophe cleanup
    assert entries[3].text == "They've locked on."

    # 5. Sound effect cue
    assert entries[4].kind == "cue"
    assert "alarm blaring" in entries[4].text

    # 6. Leading bracket speaker hint + spoken text
    assert entries[5].kind == "dialogue"
    assert entries[5].speaker_hint == "Man On P.A."
    assert entries[5].is_generic_hint is True
    assert entries[5].text == "ATTENTION, ALL PERSONNEL."

    # 7 & 8. Dual-speaker hyphen split
    assert entries[6].kind == "dialogue"
    assert entries[6].split_from_dual_cue is True
    assert entries[6].text == "What is it?"
    assert entries[7].kind == "dialogue"
    assert entries[7].split_from_dual_cue is True
    assert entries[7].text == "Romulans!"
    assert entries[6].start_sec == 90.0
    assert entries[7].end_sec == 93.0
