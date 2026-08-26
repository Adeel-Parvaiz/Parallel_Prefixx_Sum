#include <iostream>
#include <omp.h>

using namespace std;

struct alignas(64) PaddedValue
{
    long long value;
};

int main()
{
    int threads = 8;

    PaddedValue counters[8];

    #pragma omp parallel num_threads(threads)
    {
        int tid = omp_get_thread_num();

        for(long long i=0;i<100000000;i++)
            counters[tid].value++;
    }

    cout << "False sharing reduced using cache-line padding\n";

    return 0;
}
