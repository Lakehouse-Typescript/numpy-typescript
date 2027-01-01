// Run `npm run demo` from the repository root.

import { np } from "numpy-typescript";

// Estimate the fixed fee and price per kilometre from trip receipts.
const km = np.array([2, 4, 6, 8, 10]);
const fares = np.array([7.1, 11, 14.8, 19, 23.1]);
const design = np.column_stack([np.ones_like(km), km]);
const [coefficients, residuals, rank] = np.linalg.lstsq(design, fares);
const [fee, rate] = coefficients;
const estimate = np.dot([1, 12], coefficients).item();

console.log(`Fee ${fee.toFixed(2)}, rate ${rate.toFixed(2)}/km`);
console.log(`Estimated fare for 12 km: ${estimate.toFixed(2)}`);
console.log(`Rank ${rank}, squared error ${residuals.item().toFixed(2)}`);
