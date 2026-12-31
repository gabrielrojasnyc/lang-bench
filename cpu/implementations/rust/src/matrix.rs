use std::str::FromStr;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Kernel {
    Plain,
    Vectorizable,
}

impl FromStr for Kernel {
    type Err = String;

    fn from_str(name: &str) -> Result<Self, String> {
        match name {
            "plain" => Ok(Self::Plain),
            "vectorizable" => Ok(Self::Vectorizable),
            _ => Err(format!("unknown kernel: {name}")),
        }
    }
}

/// Stored row by row for the plain kernel, column by column for the vectorizable one.
pub struct Matrix {
    weights: Vec<f32>,
    rows: usize,
    cols: usize,
    kernel: Kernel,
}

impl Matrix {
    pub fn new(row_major: Vec<f32>, rows: usize, cols: usize, kernel: Kernel) -> Self {
        assert!(cols.is_multiple_of(4), "matrix width must be a multiple of 4");
        let weights = match kernel {
            Kernel::Plain => row_major,
            Kernel::Vectorizable => {
                let mut column_major = vec![0.0; row_major.len()];
                for row in 0..rows {
                    for col in 0..cols {
                        column_major[col * rows + row] = row_major[row * cols + col];
                    }
                }
                column_major
            }
        };
        Self { weights, rows, cols, kernel }
    }

    pub fn multiply(&self, x: &[f32], out: &mut [f32]) {
        match self.kernel {
            Kernel::Plain => self.multiply_by_rows(x, out),
            Kernel::Vectorizable => self.multiply_by_columns(x, out),
        }
    }

    fn multiply_by_rows(&self, x: &[f32], out: &mut [f32]) {
        for (row, y) in self.weights.chunks_exact(self.cols).zip(out) {
            let mut sum = 0.0;
            for (weight, value) in row.iter().zip(x) {
                sum += weight * value;
            }
            *y = sum;
        }
    }

    fn multiply_by_columns(&self, x: &[f32], out: &mut [f32]) {
        out.fill(0.0);
        for (block, x) in self.weights.chunks_exact(4 * self.rows).zip(x.chunks_exact(4)) {
            let (a, rest) = block.split_at(self.rows);
            let (b, rest) = rest.split_at(self.rows);
            let (c, d) = rest.split_at(self.rows);
            for ((((y, a), b), c), d) in out.iter_mut().zip(a).zip(b).zip(c).zip(d) {
                *y = *y + a * x[0] + b * x[1] + c * x[2] + d * x[3];
            }
        }
    }

    pub fn copy_row(&self, row: usize, out: &mut [f32]) {
        for (col, y) in out.iter_mut().enumerate() {
            *y = match self.kernel {
                Kernel::Plain => self.weights[row * self.cols + col],
                Kernel::Vectorizable => self.weights[col * self.rows + row],
            };
        }
    }
}
