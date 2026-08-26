#include <iostream>
#include <vector>
#include <chrono>
#include <omp.h>

using namespace std;
using namespace chrono;

int main()
{
    int n = 1000000;

    vector<int> arr(n, 1);

    auto start = high_resolution_clock::now();

    for(int step = 1; step < n; step *= 2)
    {
        #pragma omp parallel for simd
        for(int i = step; i < n; i++)
            arr[i] += arr[i - step];
    }

    auto end = high_resolution_clock::now();

    auto duration = duration_cast<milliseconds>(end - start);

    cout << "SIMD Scan Completed\n";
    cout << "Time: " << duration.count() << " ms\n";

    return 0;
}
