package generation

/*
#cgo CFLAGS: -I${SRCDIR}/../../../bridge
#cgo LDFLAGS: -L${SRCDIR}/../../../bridge/build -lgenerator -Wl,-rpath,${SRCDIR}/../../../bridge/build
#include <stdlib.h>
#include "generator.h"
*/
import "C"

import (
	"errors"
	"unsafe"
)

type engine struct{ raw *C.generator }

func openEngine(modelPath string, maxTokens int) (engine, error) {
	path := C.CString(modelPath)
	defer C.free(unsafe.Pointer(path))
	raw := C.generator_open(path, C.int32_t(maxTokens))
	if raw == nil {
		return engine{}, errors.New(C.GoString(C.generator_error()))
	}
	return engine{raw}, nil
}

func (e engine) vocabulary() int { return int(C.generator_vocabulary(e.raw)) }

// prompt returns the nanoseconds spent inside the engine.
func (e engine) prompt(tokens []int32, scores []float32) int64 {
	return checked(C.generator_prompt(e.raw, (*C.int32_t)(&tokens[0]), C.int32_t(len(tokens)), (*C.float)(&scores[0])))
}

// next returns the nanoseconds spent inside the engine.
func (e engine) next(token int32, scores []float32) int64 {
	return checked(C.generator_next(e.raw, C.int32_t(token), (*C.float)(&scores[0])))
}

func checked(ns C.int64_t) int64 {
	if ns < 0 {
		panic(C.GoString(C.generator_error()))
	}
	return int64(ns)
}
