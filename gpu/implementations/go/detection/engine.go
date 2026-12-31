package detection

/*
#cgo CFLAGS: -I${SRCDIR}/../../../bridge
#cgo LDFLAGS: -L${SRCDIR}/../../../bridge/build -ldetector -Wl,-rpath,${SRCDIR}/../../../bridge/build
#include <stdlib.h>
#include "detector.h"
*/
import "C"

import (
	"errors"
	"unsafe"
)

type engine struct{ raw *C.detector }

func openEngine(modelPath string) (engine, error) {
	path := C.CString(modelPath)
	defer C.free(unsafe.Pointer(path))
	raw := C.detector_open(path)
	if raw == nil {
		return engine{}, errors.New(C.GoString(C.detector_error()))
	}
	return engine{raw}, nil
}

// run returns the nanoseconds spent inside the engine.
func (e engine) run(pixels, predictions []float32) int64 {
	ns := C.detector_run(e.raw, (*C.float)(&pixels[0]), (*C.float)(&predictions[0]))
	if ns < 0 {
		panic(C.GoString(C.detector_error()))
	}
	return int64(ns)
}
