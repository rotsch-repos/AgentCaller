package main

import (
	"context"
	"io"
	"strings"
	"testing"
	"time"
)

func TestIsListenersSound(t *testing.T) {
	for _, s := range []string{"Ja.", "Mhm.", "Ja, genau.", "Okay, verstehe.", "Ach so.", "Alles klar.", "Ja ja.", "Hmm, okay.", "Ich verstehe."} {
		if !isListenersSound(s) {
			t.Errorf("%q is a listener's sound", s)
		}
	}
	for _, s := range []string{"", "Stopp.", "Nein.", "Moment.", "Warte mal.", "Ja, aber warte.", "Das.", "Ich.", "Ja genau das meine ich auch.", "Und Butter."} {
		if isListenersSound(s) {
			t.Errorf("%q is not a listener's sound", s)
		}
	}
}

func TestSpeechGateLongAndPause(t *testing.T) {
	g := newSpeechGate(720*time.Millisecond, 480*time.Millisecond)
	g.watch(1200*time.Millisecond, 300*time.Millisecond)
	voiced, silent := tone(1, 0.2), make([]float32, frameSamples)
	long, pauses := -1, 0
	var spoken time.Duration
	for i := 0; i < 30; i++ {
		g.feed(voiced)
		if g.long {
			if long >= 0 {
				t.Fatal("long twice")
			}
			long = i
		}
	}
	if long != 19 { // the twentieth voiced frame: 1200 ms
		t.Fatalf("long at frame %d, want 19", long)
	}
	for i := 0; i < 8; i++ {
		g.feed(silent)
		if g.pause {
			pauses++
			spoken = g.spoken
		}
	}
	if pauses != 1 || spoken != 30*60*time.Millisecond {
		t.Fatalf("%d pauses after %v of speech, want one after 1.8s", pauses, spoken)
	}
	// A pause that is not clearly shorter than the end of speech is not watched.
	g = newSpeechGate(300*time.Millisecond, 0)
	g.watch(0, 300*time.Millisecond)
	if g.pauseFrames != 0 || g.longFrames != 0 {
		t.Fatalf("watching pause %d long %d", g.pauseFrames, g.longFrames)
	}
}

// "Ja, genau." over the agent's answer: the agent talks on, and it is no turn.
func TestConversationListenersSoundDoesNotInterrupt(t *testing.T) {
	chain := &fakeChain{
		transcripts:    []string{"Erzähl mir etwas.", "Ja, genau."},
		replies:        [][]string{{"Satz eins.", "Satz zwei.", "Satz drei.", "Satz vier."}},
		sentenceFrames: 10,
	}
	l := startLine(t, converseConfig{llm: LLMConfig{Prompt: "P"}, bargeListen: 1200 * time.Millisecond}, chain.chain())
	l.peerSays(10)
	l.awaitSent(3)
	l.peerSays(12) // 720 ms: without -barge-in-listen this stops the agent
	e := l.await("reply", 1)
	if e["interrupted"] != false || e["text"] != "Satz eins. Satz zwei. Satz drei. Satz vier." {
		t.Fatalf("reply: %v", e)
	}
	if e := l.await("heard", 2); e["backchannel"] != "Ja, genau." || e["text"] != "" {
		t.Fatalf("heard: %v", e)
	}
	l.awaitSent(40)
	if n := len(l.all("flushed")); n != 0 {
		t.Fatalf("%d flushes for a listener's sound; events:\n%s", n, l.events.String())
	}
	if n := len(chain.questions()); n != 1 {
		t.Fatalf("%d questions: the listener's sound was answered", n)
	}
	l.cancel()
	if err := <-l.result; err != nil {
		t.Fatal(err)
	}
}

// "Warte mal." over the agent's answer, just as short: the agent stops and answers.
func TestConversationObjectionInterrupts(t *testing.T) {
	chain := &fakeChain{
		transcripts:    []string{"Erzähl mir etwas.", "Warte mal.", "Warte mal."},
		replies:        [][]string{{"Satz eins.", "Satz zwei.", "Satz drei.", "Satz vier.", "Satz fünf.", "Satz sechs.", "Satz sieben.", "Satz acht."}, {"Ja?"}},
		sentenceFrames: 10,
	}
	l := startLine(t, converseConfig{llm: LLMConfig{Prompt: "P"}, bargeListen: 1200 * time.Millisecond}, chain.chain())
	l.peerSays(10)
	l.awaitSent(3)
	l.peerSays(12)
	e := l.await("reply", 1)
	if e["interrupted"] != true || strings.Contains(e["text"].(string), "acht") {
		t.Fatalf("reply: %v", e)
	}
	if e := l.await("reply", 2); e["text"] != "Ja?" {
		t.Fatalf("second reply: %v", e)
	}
	if sent := l.sentFrames(); sent >= 80 {
		t.Fatalf("the peer heard %d frames: the answer played to the end", sent)
	}
	l.cancel()
	if err := <-l.result; err != nil {
		t.Fatal(err)
	}
}

// Speech that goes on is no listener's sound, whatever it will turn out to say: the
// agent stops before the peer has finished.
func TestConversationLongSpeechInterruptsAtOnce(t *testing.T) {
	chain := &fakeChain{
		transcripts:    []string{"Erzähl mir etwas.", "Ja, genau."},
		replies:        [][]string{{"Satz eins.", "Satz zwei.", "Satz drei.", "Satz vier.", "Satz fünf.", "Satz sechs.", "Satz sieben.", "Satz acht."}, {"Gut."}},
		sentenceFrames: 10,
	}
	l := startLine(t, converseConfig{llm: LLMConfig{Prompt: "P"}, bargeListen: 600 * time.Millisecond}, chain.chain())
	l.peerSays(10)
	l.awaitSent(3)
	l.peerSays(30)
	l.await("flushed", 1)
	if n := len(l.all("speech_end")); n != 1 {
		t.Fatalf("flushed after %d ends of speech: the agent waited for the peer to finish", n)
	}
	if e := l.await("reply", 1); e["interrupted"] != true {
		t.Fatalf("reply: %v", e)
	}
	l.cancel()
	if err := <-l.result; err != nil {
		t.Fatal(err)
	}
}

// A peer who talks for a while and takes a breath hears "mhm"; the agent's answer
// follows when the peer has finished, and the sound is not part of it.
func TestConversationHums(t *testing.T) {
	chain := &fakeChain{transcripts: []string{"Eine lange Geschichte."}, replies: [][]string{{"Aha."}}, sentenceFrames: 5}
	vc := chain.chain()
	speak := vc.speak
	vc.speak = func(ctx context.Context, text string, w io.Writer) error {
		if text == "Mhm." {
			_, err := w.Write(pcm16(tone(3, 0.3)))
			return err
		}
		return speak(ctx, text, w)
	}
	cfg := converseConfig{llm: LLMConfig{Prompt: "P"}, hums: []string{"Mhm."}, humAfter: 600 * time.Millisecond}
	l := startLineWith(t, cfg, vc, func(c *conversation) { c.cfg.call.endSilence = 720 * time.Millisecond })
	l.await("backchannels_ready", 1)
	l.peerSays(20)
	// a breath of 420 ms, then on
	l.mu.Lock()
	for i := 0; i < 7; i++ {
		l.peer = append(l.peer, make([]float32, frameSamples))
	}
	l.mu.Unlock()
	l.peerSays(10)
	if e := l.await("backchannel", 1); e["spoken"].(float64) < 1.1 {
		t.Fatalf("backchannel: %v", e)
	}
	e := l.await("reply", 1)
	if e["text"] != "Aha." || e["interrupted"] != false {
		t.Fatalf("reply: %v", e)
	}
	if n := len(l.all("backchannel")); n != 1 {
		t.Fatalf("%d listener's sounds, want one", n)
	}
	if n := len(l.all("speech_end")); n != 1 {
		t.Fatalf("%d ends of speech: the breath ended the turn", n)
	}
	l.cancel()
	if err := <-l.result; err != nil {
		t.Fatal(err)
	}
}

func TestTrimHum(t *testing.T) {
	rate := 16000
	silence := make([]float32, rate/2)
	pcm := append(append(pcm16(silence), pcm16(tone(3, 0.3))...), pcm16(silence)...)
	got := trimHum(pcm, rate)
	ms := len(got) / 2 * 1000 / rate
	if ms < 170 || ms > 230 {
		t.Fatalf("trimmed to %d ms, want the 180 ms of sound and a little around it", ms)
	}
	if trimHum(pcm16(silence), rate) != nil {
		t.Fatal("silence is no sound")
	}
}
