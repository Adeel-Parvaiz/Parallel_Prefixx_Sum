#include <mpi.h>
#include <iostream>
#include <vector>
#include <cstdlib>

using namespace std;

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int n = 16;

    vector<int> data;

    if(rank == 0)
    {
        data.resize(n);
        for(int i=0;i<n;i++)
            data[i] = i + 1;
    }

    int local_n = n / size;

    vector<int> local(local_n);

    MPI_Scatter(data.data(), local_n, MPI_INT,
                local.data(), local_n, MPI_INT,
                0, MPI_COMM_WORLD);

    double start = MPI_Wtime();

    for(int i=1;i<local_n;i++)
        local[i] += local[i-1];

    int local_sum = local[local_n - 1];

    int offset;

    MPI_Scan(&local_sum, &offset, 1,
             MPI_INT, MPI_SUM, MPI_COMM_WORLD);

    offset -= local_sum;

    for(int i=0;i<local_n;i++)
        local[i] += offset;

    double end = MPI_Wtime();

    vector<int> result;

    if(rank == 0)
        result.resize(n);

    MPI_Gather(local.data(), local_n, MPI_INT,
               result.data(), local_n, MPI_INT,
               0, MPI_COMM_WORLD);

    if(rank == 0)
    {
        cout << "MPI Prefix Sum Result:\n";

        for(int x : result)
            cout << x << " ";

        cout << "\nExecution Time: "
             << end - start << " seconds\n";
    }

    MPI_Finalize();

    return 0;
}
