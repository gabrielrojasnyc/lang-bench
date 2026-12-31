// Usage: tokens <model> <kernel> <steps>
// Prints the token ids on line 1 and the final logits on line 2.
package main

import (
	"fmt"
	"log"
	"os"
	"strconv"
	"strings"

	"langbench"
)

func main() {
	if len(os.Args) != 4 {
		log.Fatal("usage: tokens <model> <kernel> <steps>")
	}
	kernel, err := langbench.ParseKernel(os.Args[2])
	if err != nil {
		log.Fatal(err)
	}
	steps, err := strconv.Atoi(os.Args[3])
	if err != nil {
		log.Fatal(err)
	}
	model, err := langbench.Load(os.Args[1], kernel)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(join(model.Generate(steps).Tokens))
	fmt.Println(join(model.Logits()))
}

func join[T any](values []T) string {
	return strings.Trim(fmt.Sprint(values), "[]")
}
