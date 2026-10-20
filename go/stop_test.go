package thenoise

import (
	"context"
	"errors"
	"net/http"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	inference "github.com/openabstractions/abstraction-inference/go"
	wire "github.com/openabstractions/abstraction-inference/go/abstraction/inference/api"
	resource "github.com/openabstractions/abstraction-resource/go/client"
	"github.com/openabstractions/abstraction-resource/go/holder"
)

type noiseTestTree struct {
	stop func() error
	wait func() (int, error)
}

func (*noiseTestTree) PID() int             { return 0 }
func (p *noiseTestTree) Stop() error        { return p.stop() }
func (p *noiseTestTree) Wait() (int, error) { return p.wait() }

type noiseTestTransport func(*http.Request) (*http.Response, error)

func (f noiseTestTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	return f(req)
}

type noiseTestBody func([]byte) (int, error)

func (f noiseTestBody) Read(buf []byte) (int, error) { return f(buf) }
func (f noiseTestBody) Close() error                 { return nil }

func TestTransportFailureReportsUnconfirmedStopAndKeepsTheSlot(t *testing.T) {
	t.Run("request", func(t *testing.T) { checkNoiseTransportStop(t, false, false) })
	t.Run("body after headers", func(t *testing.T) { checkNoiseTransportStop(t, true, false) })
	t.Run("caller cancels while reading body", func(t *testing.T) { checkNoiseTransportStop(t, true, true) })
}

func checkNoiseTransportStop(t *testing.T, headers, cancelFirst bool) {
	t.Helper()
	synctest.Test(t, func(t *testing.T) {
		transportErr := errors.New("fixture transport failure")
		nativeStopErr := errors.New("fixture native stop failure")
		logged := make(chan error, 6)
		report := func(err error) { logged <- err }
		requested, breakTransport := make(chan struct{}), make(chan struct{})
		rootExited := make(chan struct{})
		releaseRoot := sync.OnceFunc(func() { close(rootExited) })
		t.Cleanup(releaseRoot)
		inStop := make(chan struct{})
		var sends, stops atomic.Int32
		client := &http.Client{Transport: noiseTestTransport(func(req *http.Request) (*http.Response, error) {
			if sends.Add(1) != 1 {
				return nil, errors.New("a second render reached the stopped generation")
			}
			failRead := func() error {
				close(requested)
				select {
				case <-breakTransport:
					return transportErr
				case <-req.Context().Done():
					return req.Context().Err()
				}
			}
			if headers {
				body := noiseTestBody(func([]byte) (int, error) { return 0, failRead() })
				return &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": {"image/png"}}, Body: body}, nil
			}
			return nil, failRead()
		})}
		p := &engineProcess{owner: &Runtime{cfg: ManagedConfig{OnError: report}},
			cleaned: make(chan struct{}), forceTimeout: time.Second, proc: &noiseTestTree{
				stop: func() error {
					if stops.Add(1) == 1 {
						close(inStop)
					}
					return nativeStopErr
				},
				wait: func() (int, error) { <-rootExited; return 0, nil },
			}}
		go p.watch(nil)
		e := newEngine(Config{Endpoint: "http://fixture", Model: "flux_klein", MaxRun: time.Minute}, client, p.stopAndWait)
		e.onError = report

		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		first, queued := make(chan inference.ImageEngineReply, 1), make(chan inference.ImageEngineReply, 1)
		req := requestFor(wire.ImageModeGenerate)
		go func() { first <- e.Run(ctx, req.Model, req, nil, nil) }()
		<-requested
		go func() { queued <- e.Run(t.Context(), req.Model, req, nil, nil) }()
		synctest.Wait()

		start := time.Now()
		if cancelFirst {
			cancel()
			<-inStop
			// The body stays blocked until Run closes its request context.
		} else {
			close(breakTransport)
			<-inStop
			cancel()
		}
		synctest.Wait()
		select {
		case got := <-first:
			t.Fatalf("caller completed before the stop budget or exit: %+v", got)
		default:
		}
		if got := <-first; got.Outcome != wire.ReplyOutcomeUnavailable || !got.StopUnconfirmed || len(got.Images) != 0 {
			t.Fatalf("render outcome after an unconfirmed stop: %+v", got)
		}
		if elapsed := time.Since(start); elapsed != time.Second {
			t.Fatalf("shutdown took %s, want a single stop budget", elapsed)
		}
		synctest.Wait()
		select {
		case got := <-queued:
			t.Fatalf("queued render left the slot before confirmed exit: %+v", got)
		default:
		}
		waiting, cancelWaiting := context.WithCancel(t.Context())
		refused := make(chan inference.ImageEngineReply, 1)
		go func() { refused <- e.Run(waiting, req.Model, req, nil, nil) }()
		synctest.Wait()
		cancelWaiting()
		if got := <-refused; got.Outcome != wire.ReplyOutcomeCancelled || got.Reason != "caller" || got.StopUnconfirmed {
			t.Fatalf("cancel while waiting did not keep its ordinary outcome: %+v", got)
		}
		if got := p.stopAndWait(); !errors.Is(got, errEngineStopDeadline) || stops.Load() != 1 || sends.Load() != 1 {
			t.Fatalf("unexpected second stop observation: %v, stops=%d renders=%d", got, stops.Load(), sends.Load())
		}
		synctest.Wait()
		var sawTransport, sawContextCancel, sawNativeStop, sawDeadline bool
		for len(logged) > 0 {
			err := <-logged
			sawTransport = sawTransport || errors.Is(err, transportErr)
			sawContextCancel = sawContextCancel || errors.Is(err, context.Canceled)
			sawNativeStop = sawNativeStop || errors.Is(err, nativeStopErr)
			sawDeadline = sawDeadline || errors.Is(err, errEngineStopDeadline)
		}
		if !sawNativeStop || !sawDeadline {
			t.Fatalf("stop diagnostics lost: native stop=%v deadline=%v", sawNativeStop, sawDeadline)
		}
		if sawTransport != !cancelFirst || sawContextCancel {
			t.Fatalf("unexpected transport diagnostics: independent failure=%v context cancellation=%v", sawTransport, sawContextCancel)
		}
		releaseRoot()
		if got := <-queued; got.Outcome != wire.ReplyOutcomeUnsupportedFeature || got.Reason != "engine:stopped" {
			t.Fatalf("late confirmed exit did not retire the direct engine: %+v", got)
		}
	})
}

type noiseTestLeases struct {
	holder.Leases
	acquired, released int
}

func (l *noiseTestLeases) Acquire(name string, amount int64, _ time.Duration) (resource.AcquireResult, error) {
	l.acquired++
	return resource.AcquireResult{Outcome: resource.AcquireOutcomeAcquired,
		Lease: &resource.Lease{ID: "fixture-grant", Resource: name, Amount: amount}}, nil
}

func (l *noiseTestLeases) Release(id string) (resource.LeaseChange, error) {
	if id != "fixture-grant" {
		return resource.LeaseChange{}, errors.New("unexpected fixture grant")
	}
	l.released++
	return resource.LeaseChange{Applied: true}, nil
}

func TestFailedEndpointHandoffKeepsLeaseUntilJoinedCleanup(t *testing.T) {
	for _, waitErr := range []error{nil, errors.New("fixture exit observation failed")} {
		name := "late confirmed exit"
		if waitErr != nil {
			name = "unconfirmed terminal observation"
		}
		t.Run(name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				book := &noiseTestLeases{}
				h, err := holder.New(holder.Options{Leases: book, Resource: "memory", OnError: func(error) {}})
				if err != nil {
					t.Fatal(err)
				}
				logged := make(chan error, 6)
				r := &Runtime{cfg: ManagedConfig{OnError: func(err error) { logged <- err }}}
				failedHandoff := errors.New("fixture endpoint handoff failure")
				allowExit, allowCleanup := make(chan struct{}, 1), make(chan struct{}, 1)
				defer close(allowExit)
				defer close(allowCleanup)
				var stops, cleanups atomic.Int32
				p := &engineProcess{owner: r, cleaned: make(chan struct{}), forceTimeout: time.Second,
					proc: &noiseTestTree{
						stop: func() error { stops.Add(1); return nil },
						wait: func() (int, error) { <-allowExit; return 0, waitErr },
					}}
				prepare := func() (holder.Component, error) {
					return holder.Component{Amount: 1, Start: func(context.Context) (holder.Owned, error) {
						return r.adoptStarted(p, failedHandoff, func() error {
							cleanups.Add(1)
							<-allowCleanup
							return nil
						})
					}}, nil
				}
				checkHeld := func() {
					t.Helper()
					id, loaded := h.Snapshot("test-model")
					if id != "fixture-grant" || loaded || book.acquired != 1 || book.released != 0 || p.Alive() || r.current != nil {
						t.Fatalf("rejected occurrence: lease=%q loaded=%v acquired=%d released=%d alive=%v",
							id, loaded, book.acquired, book.released, p.Alive())
					}
				}
				if err := h.Ensure(context.Background(), "test-model", prepare); !errors.Is(err, failedHandoff) {
					t.Fatalf("endpoint failure lost: %v", err)
				}
				checkHeld()
				if err := h.Ensure(context.Background(), "test-model", prepare); !errors.Is(err, failedHandoff) {
					t.Fatalf("held occurrence allowed a second start: %v", err)
				}
				checkHeld()

				allowExit <- struct{}{}
				synctest.Wait()
				if h.Unload("test-model", "test cleanup") {
					t.Fatal("returned the lease before a verified exit and joined cleanup")
				}
				checkHeld()
				if waitErr != nil {
					if len(logged) != 1 || !errors.Is(<-logged, waitErr) || cleanups.Load() != 0 {
						t.Fatal("unconfirmed exit lost the wait error or cleaned up its holds")
					}
				} else {
					allowCleanup <- struct{}{}
					synctest.Wait()
					if !h.Unload("test-model", "test cleanup") || book.released != 1 || cleanups.Load() != 1 {
						t.Fatalf("confirmed joined cleanup did not return the lease once: releases=%d cleanups=%d", book.released, cleanups.Load())
					}
				}
				if stops.Load() != 1 {
					t.Fatalf("reissued native stop %d times", stops.Load())
				}
			})
		})
	}
}
