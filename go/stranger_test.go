package thenoise

import (
	"fmt"
	"io"
	"net"
	"time"
)

// strangerVariable makes this test binary a stranger process: it dials the
// socket the variable names, sends one HTTP request and prints how many
// bytes of answer it read (strangerMain).
const strangerVariable = "OA_THENOISE_STRANGER"

// strangerMain is the stranger: "read=<n>" with the bytes it read before
// the connection closed or ten seconds passed.
// One local request suffices to observe the stranger's refusal. Keep its
// existing I/O ceiling so a test failure cannot leave the helper blocked.
const shimStrangerIOBudget = 10 * time.Second

func strangerMain(socket string) int {
	c, err := net.DialTimeout("unix", socket, 10*time.Second)
	if err != nil {
		fmt.Printf("dial=%v\n", err)
		return 0
	}
	defer c.Close()
	//unchecked: a failed deadline shows as a long read
	c.SetDeadline(time.Now().Add(shimStrangerIOBudget))
	//unchecked: a refused write shows as no answer
	c.Write([]byte("GET /health HTTP/1.1\r\nHost: engine\r\nConnection: close\r\n\r\n"))
	data, err := io.ReadAll(c)
	fmt.Printf("read=%d err=%v\n", len(data), err)
	return 0
}
