#include <iostream>
#include <vector>
#include <omp.h>

using namespace std;

int main()
{
    vector<int> values = {1,2,3,4,5,6};
    vector<int> flags  = {1,0,1,0,0,1};

    int n = values.size();

    vector<int> result(n);

    result[0] = values[0];

    #pragma omp parallel for
    for(int i=1;i<n;i++)
    {
        if(flags[i] == 1)
            result[i] = values[i];
        else
            result[i] = result[i-1] + values[i];
    }

    cout << "Segmented Scan Result:\n";

    for(int x : result)
        cout << x << " ";

    cout << endl;

    return 0;
}
