package main

import (
	"bytes"
	"context"
	"io"
	"math"
	"strings"
	"time"
	"unicode"
)

// Two things a listener does on a telephone, and that the agent did not know:
//
//   - The peer says "ja", "mhm" or "genau" while the agent talks. That is not taking the
//     word, and the agent talks on (-barge-in-listen). Whether it was, is known only once
//     the words are: so the agent is not stopped by the sound, but by what was said, or
//     by speech that has lasted too long to be a listener's sound.
//   - The agent says "mhm" in a breath of a peer who has been talking for a while
//     (-backchannel), so that the line is not dead until the peer has finished.

const (
	// humPause is the breath of the peer's in which the agent makes its sound.
	humPause = 300 * time.Millisecond
	// humGap is the least time between two of them.
	humGap = 6 * time.Second
	// humLongest is the longest a listener's sound may be; a speech command that makes
	// more of "Mhm." than this has said something else.
	humLongest = 1200 * time.Millisecond
	// humLevel makes it quieter than an answer: it is said into the peer's speech.
	humLevel = 0.6
)

// listenersWords are what somebody says to show that they are listening. A stretch of
// speech made of nothing else, and short, is no turn.
var listenersWords = map[string]bool{
	"ja": true, "jaja": true, "jo": true, "joo": true, "jep": true, "yes": true, "yeah": true, "yep": true,
	"mhm": true, "mh": true, "mm": true, "mmh": true, "hm": true, "hmm": true, "hmhm": true, "aha": true, "ah": true, "oh": true, "ach": true,
	"ok": true, "okay": true, "oke": true, "gut": true, "genau": true, "stimmt": true, "klar": true, "richtig": true, "eben": true,
	"verstehe": true, "verstanden": true, "super": true, "schön": true, "cool": true, "wow": true, "interessant": true, "right": true, "sure": true,
	// only together with one of the above, see isListenersSound
	"so": true, "alles": true, "na": true, "ich": true, "das": true,
}

// listenersFillers do not make a listener's sound on their own: "das" or "ich" begins a sentence.
var listenersFillers = map[string]bool{"so": true, "alles": true, "na": true, "ich": true, "das": true}

// isListenersSound tells whether text is no more than "ja", "mhm, okay", "ach so",
// "alles klar", "ich verstehe": what a listener says without wanting the word.
func isListenersSound(text string) bool {
	words := strings.FieldsFunc(strings.ToLower(text), func(r rune) bool { return !unicode.IsLetter(r) })
	if len(words) == 0 || len(words) > 4 {
		return false
	}
	real := 0
	for _, w := range words {
		if !listenersWords[w] {
			return false
		}
		if !listenersFillers[w] {
			real++
		}
	}
	return real > 0 || strings.Join(words, " ") == "ach so"
}

// talking tells whether the agent holds the word: it is answering, or what it said is
// still being played. Its own listener's sound does not count.
func (c *conversation) talking() bool {
	left := c.say.remaining()
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.cancelTurn != nil || left > 0 && time.Now().After(c.humUntil)
}

// cutIn stops the agent for the peer: the turn, what is written, what is queued.
func (c *conversation) cutIn(ctx context.Context) {
	c.mu.Lock()
	stop := c.cancelTurn
	c.mu.Unlock()
	if stop != nil {
		stop()
	}
	c.say.cut()
	c.command(ctx, "flush")
}

// weigh hears what the peer said over the agent. A listener's sound, or no words at
// all, changes nothing: the agent talks on and the sound is no turn. Anything else
// stops the agent and is answered.
func (c *conversation) weigh(ctx context.Context, s segment, queue func(segment)) {
	pcm := c.stretch(ctx, s)
	if len(pcm) == 0 {
		return
	}
	text, err := c.chain.listen(ctx, pcm)
	if ctx.Err() != nil {
		return
	}
	if err == nil {
		text, _ = c.cfg.guard.redact(strings.TrimSpace(text))
		if text == "" || isTranscriptionNoise(text) || tooMuchForItsLength(text, s.dur) {
			c.events.emit("heard", map[string]any{"text": "", "ignored": text, "at": s.at.Seconds(), "over": true})
			return
		}
		if isListenersSound(text) {
			c.events.emit("heard", map[string]any{"text": "", "backchannel": text, "at": s.at.Seconds(), "over": true})
			return
		}
	}
	// Not understood counts as an objection: better to stop once too often.
	c.cutIn(ctx)
	queue(s)
}

// hasHums tells whether any voice has a listener's sound.
func (c *conversation) hasHums() bool {
	if len(c.cfg.hums) > 0 {
		return true
	}
	for _, v := range c.cfg.voices {
		if len(v.Backchannels) > 0 {
			return true
		}
	}
	return false
}

// prepareHums speaks every voice's listener's sounds once, ahead of time: in the
// conversation there is no time to make one.
func (c *conversation) prepareHums(ctx context.Context) {
	if !c.hasHums() {
		return
	}
	type voice struct {
		texts []string
		speak func(ctx context.Context, text string, w io.Writer) error
	}
	var voices []voice
	if len(c.cfg.voices) == 0 {
		voices = []voice{{c.cfg.hums, c.chain.speak}}
	}
	for _, v := range c.cfg.voices {
		texts, speak := v.Backchannels, v.speak
		if len(texts) == 0 {
			texts = c.cfg.hums
		}
		if speak == nil {
			speak = c.chain.speak
		}
		voices = append(voices, voice{texts, speak})
	}
	ready := make([][][]byte, len(voices))
	made := 0
	for i, v := range voices {
		for _, text := range v.texts {
			if v.speak == nil || ctx.Err() != nil {
				break
			}
			var buf bytes.Buffer
			if err := v.speak(ctx, text, &buf); err != nil {
				c.events.emit("backchannel_error", map[string]any{"text": text, "error": err.Error()})
				continue
			}
			pcm := trimHum(buf.Bytes(), c.cfg.call.inRate)
			if dur := time.Duration(len(pcm)/2) * time.Second / time.Duration(c.cfg.call.inRate); len(pcm) == 0 || dur > humLongest {
				c.events.emit("backchannel_error", map[string]any{"text": text, "error": "not a short sound", "ms": dur.Milliseconds()})
				continue
			}
			ready[i] = append(ready[i], pcm)
			made++
		}
	}
	c.mu.Lock()
	c.hums = ready
	c.mu.Unlock()
	c.events.emit("backchannels_ready", map[string]any{"count": made})
}

// trimHum cuts the silence around a spoken sound, softens its edges and turns it down.
func trimHum(pcm []byte, rate int) []byte {
	n := len(pcm) / 2
	at := func(i int) float64 { return float64(int16(uint16(pcm[2*i]) | uint16(pcm[2*i+1])<<8)) }
	const quiet = 400 // of 32768: below this it is the room, not the voice
	first, last := 0, n-1
	for first < n && math.Abs(at(first)) < quiet {
		first++
	}
	for last > first && math.Abs(at(last)) < quiet {
		last--
	}
	if first >= n {
		return nil
	}
	pad := rate * 20 / 1000
	first, last = max(0, first-pad), min(n-1, last+pad)
	out := make([]byte, 0, 2*(last-first+1))
	fade := rate * 10 / 1000
	for i := first; i <= last; i++ {
		v := at(i) * humLevel
		if d := min(i-first, last-i); d < fade {
			v *= float64(d) / float64(fade)
		}
		s := int16(math.Round(v))
		out = append(out, byte(s), byte(uint16(s)>>8))
	}
	return out
}

// hum says a listener's sound into a breath of the peer's, if this is the moment: the
// peer has been talking for a while, the agent has nothing to say, and the last sound
// is not long ago.
func (c *conversation) hum(ctx context.Context, spoken time.Duration) {
	if spoken < c.cfg.humAfter || c.say.remaining() > 0 {
		return
	}
	now := time.Now()
	c.mu.Lock()
	var pcm []byte
	if c.cancelTurn == nil && !c.greetOwed && c.voice < len(c.hums) && len(c.hums[c.voice]) > 0 && now.Sub(c.humLast) >= humGap {
		mine := c.hums[c.voice]
		pcm = mine[c.humNext%len(mine)]
		c.humNext++
		c.humLast = now
		c.humUntil = now.Add(time.Duration(len(pcm)/2)*time.Second/time.Duration(c.cfg.call.inRate) + 200*time.Millisecond)
	}
	c.mu.Unlock()
	if pcm == nil {
		return
	}
	c.events.emit("backchannel", map[string]any{"ms": int64(len(pcm)/2) * 1000 / int64(c.cfg.call.inRate), "spoken": spoken.Seconds()})
	go func() { _ = c.say.write(ctx, pcm) }()
}
