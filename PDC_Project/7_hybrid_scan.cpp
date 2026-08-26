#include <mpi.h>
#include <omp.h>
#include <iostream>
#include <vector>

using namespace std;

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

    int rank, size;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int n = 1000000;

    vector<int> data;

    if(rank == 0)
    {
        data.resize(n);

        for(int i=0;i<n;i++)
            data[i] = 1;
    }

    int local_n = n / size;

    vector<int> local(local_n);

    MPI_Scatter(data.data(), local_n, MPI_INT,
                local.data(), local_n, MPI_INT,
                0, MPI_COMM_WORLD);

    double start = MPI_Wtime();

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        int threads = omp_get_num_threads();

        int chunk = local_n / threads;

        int begin = tid * chunk;
        int end = (tid == threads - 1)
                    ? local_n
                    : begin + chunk;

        for(int i = begin + 1; i < end; i++)
            local[i] += local[i - 1];

        #pragma omp barrier

        #pragma omp single
        {
            for(int t=1;t<threads;t++)
            {
                int idx = t * chunk;
                int offset = local[idx - 1];

                int limit = (t == threads - 1)
                              ? local_n
                              : idx + chunk;

                for(int j=idx;j<limit;j++)
                    local[j] += offset;
            }
        }
    }

    int local_sum = local[local_n - 1];

    int offset;

    MPI_Scan(&local_sum, &offset, 1,
             MPI_INT, MPI_SUM, MPI_COMM_WORLD);

    offset -= local_sum;

    #pragma omp parallel for
    for(int i=0;i<local_n;i++)
        local[i] += offset;

    double end = MPI_Wtime();

    if(rank == 0)
    {
        cout << "Hybrid MPI + OpenMP Scan Completed\n";
        cout << "Execution Time: "
             << end - start << " seconds\n";
    }

    MPI_Finalize();

    return 0;
}
